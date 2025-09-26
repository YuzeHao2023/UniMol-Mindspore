#!/usr/bin/env python3 -u
# Copyright (c) DP Techonology, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import logging
import os
import sys
import pickle
import mindspore as ms
from mindspore import Tensor, set_context, get_context
from unicore import checkpoint_utils, options, utils
from unicore.log_utils import progress_bar
from unicore import tasks

# 设置Ascend设备（单卡环境）
set_context(device_target="Ascend")

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=os.environ.get("LOGLEVEL", "INFO").upper(),
    stream=sys.stdout,
)
logger = logging.getLogger("unimol.inference")


def main(args):
    assert (
        args.batch_size is not None
    ), "Must specify batch size either with --batch-size"

    use_fp16 = args.fp16
    # 单卡Ascend环境，无需CPU判断
    use_ascend = get_context("device_target") == "Ascend"

    # 单卡环境，无需分布式处理
    data_parallel_world_size = 1
    data_parallel_rank = 0

    # 加载模型
    logger.info(f"loading model(s) from {args.path}")
    # MindSpore加载 checkpoint（假设checkpoint_utils已适配）
    state = checkpoint_utils.load_checkpoint_to_cpu(args.path)
    task = tasks.setup_task(args)
    model = task.build_model(args)
    # 加载模型参数（MindSpore中load_state_dict与PyTorch类似）
    model.load_state_dict(state["model"], strict=False)

    # 模型数据类型设置（FP16）
    if use_ascend and use_fp16:
        model.set_dtype(ms.float16)

    # 打印参数
    logger.info(args)

    # 构建损失函数
    loss = task.build_loss(args)
    loss.set_train(False)  # MindSpore中设置评估模式

    for subset in args.valid_subset.split(","):
        try:
            task.load_dataset(subset, combine=False, epoch=1)
            dataset = task.dataset(subset)
        except KeyError:
            raise Exception(f"Cannot find dataset: {subset}")

    if not os.path.exists(args.results_path):
        os.makedirs(args.results_path)
    try:
        fname = args.path.split("/")[-2]
    except:
        fname = 'infer'
    save_path = os.path.join(args.results_path, f"{fname}_{subset}.out.pkl")

    # 初始化数据迭代器
    itr = task.get_batch_iterator(
        dataset=dataset,
        batch_size=args.batch_size,
        ignore_invalid_inputs=True,
        required_batch_size_multiple=args.required_batch_size_multiple,
        seed=args.seed,
        num_shards=data_parallel_world_size,
        shard_id=data_parallel_rank,
        num_workers=args.num_workers,
        data_buffer_size=args.data_buffer_size,
    ).next_epoch_itr(shuffle=False)

    progress = progress_bar.progress_bar(
        itr,
        log_format=args.log_format,
        log_interval=args.log_interval,
        prefix=f"valid on '{subset}' subset",
        default_log_format=("tqdm" if not args.no_progress_bar else "simple"),
    )

    log_outputs = []
    for i, sample in enumerate(progress):
        # MindSpore中无需显式移动数据到设备（自动根据context处理）
        # 若数据为numpy格式，转换为MindSpore张量
        if isinstance(sample, dict):
            sample = {k: Tensor(v) if not isinstance(v, Tensor) else v for k, v in sample.items()}
        if len(sample) == 0:
            continue
        # 验证步骤（MindSpore中推理无需特殊梯度设置）
        _, _, log_output = task.valid_step(sample, model, loss, test=True)
        progress.log({}, step=i)
        log_outputs.append(log_output)

    pickle.dump(log_outputs, open(save_path, "wb"))
    logger.info("Done inference! ")
    return None


def cli_main():
    parser = options.get_validation_parser()
    options.add_model_args(parser)
    args = options.parse_args_and_arch(parser)

    # 单卡环境，无需分布式调用
    main(args)


if __name__ == "__main__":
    cli_main()
# import logging
# import os
# import sys
# import pickle
# import torch
# from unicore import checkpoint_utils, distributed_utils, options, utils
# from unicore.logging import progress_bar
# from unicore import tasks

# logging.basicConfig(
#     format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
#     datefmt="%Y-%m-%d %H:%M:%S",
#     level=os.environ.get("LOGLEVEL", "INFO").upper(),
#     stream=sys.stdout,
# )
# logger = logging.getLogger("unimol.inference")


# def main(args):

#     assert (
#         args.batch_size is not None
#     ), "Must specify batch size either with --batch-size"

#     use_fp16 = args.fp16
#     use_cuda = torch.cuda.is_available() and not args.cpu

#     if use_cuda:
#         torch.cuda.set_device(args.device_id)

#     if args.distributed_world_size > 1:
#         data_parallel_world_size = distributed_utils.get_data_parallel_world_size()
#         data_parallel_rank = distributed_utils.get_data_parallel_rank()
#     else:
#         data_parallel_world_size = 1
#         data_parallel_rank = 0

#     # Load model
#     logger.info("loading model(s) from {}".format(args.path))
#     state = checkpoint_utils.load_checkpoint_to_cpu(args.path)
#     task = tasks.setup_task(args)
#     model = task.build_model(args)
#     model.load_state_dict(state["model"], strict=False)

#     # Move models to GPU
#     if use_cuda:
#         model.cuda()
#         # fp16 only supported on CUDA for fused kernels
#         if use_fp16:
#             model.half()

#     # Print args
#     logger.info(args)

#     # Build loss
#     loss = task.build_loss(args)
#     loss.eval()

#     for subset in args.valid_subset.split(","):
#         try:
#             task.load_dataset(subset, combine=False, epoch=1)
#             dataset = task.dataset(subset)
#         except KeyError:
#             raise Exception("Cannot find dataset: " + subset)

#         if not os.path.exists(args.results_path):
#             os.makedirs(args.results_path)
#         try:
#             fname = (args.path).split("/")[-2]
#         except:
#             fname = 'infer'
#         save_path = os.path.join(args.results_path, fname + "_" + subset + ".out.pkl")
#         # Initialize data iterator
#         itr = task.get_batch_iterator(
#             dataset=dataset,
#             batch_size=args.batch_size,
#             ignore_invalid_inputs=True,
#             required_batch_size_multiple=args.required_batch_size_multiple,
#             seed=args.seed,
#             num_shards=data_parallel_world_size,
#             shard_id=data_parallel_rank,
#             num_workers=args.num_workers,
#             data_buffer_size=args.data_buffer_size,
#         ).next_epoch_itr(shuffle=False)
#         progress = progress_bar.progress_bar(
#             itr,
#             log_format=args.log_format,
#             log_interval=args.log_interval,
#             prefix=f"valid on '{subset}' subset",
#             default_log_format=("tqdm" if not args.no_progress_bar else "simple"),
#         )
#         log_outputs = []
#         for i, sample in enumerate(progress):
#             sample = utils.move_to_cuda(sample) if use_cuda else sample
#             if len(sample) == 0:
#                 continue
#             _, _, log_output = task.valid_step(sample, model, loss, test=True)
#             progress.log({}, step=i)
#             log_outputs.append(log_output)
#         pickle.dump(log_outputs, open(save_path, "wb"))
#         logger.info("Done inference! ")
#     return None


# def cli_main():
#     parser = options.get_validation_parser()
#     options.add_model_args(parser)
#     args = options.parse_args_and_arch(parser)

#     distributed_utils.call_main(args, main)


# if __name__ == "__main__":
#     cli_main()
