"""把 qlib 官方 benchmark 的 workflow YAML 适配到本地数据集.

官方 YAML 面向 `~/.qlib/qlib_data/cn_data` 且用 2008-2020 的时间划分.
本项目的数据集是 cn_data_akshare (2010-2026), 因此需要替换:
  - provider_uri -> 本地数据集路径
  - 时间划分   -> 映射到本地数据实际覆盖区间
  - num_threads -> 按本机 CPU 数收敛

采用文本级替换而非 YAML 反序列化, 是为了保留原文件里的 &anchor / *alias
引用(data_handler_config 被多个字段复用), ruamel 的往返序列化无法可靠保持.

用法:
    python scripts/adapt_workflow.py --src <官方yaml> --dst <输出yaml> [--market csi300]
"""

import argparse
import os
import re
import sys

# 官方 2008-2020 -> 本地 2010-2026 的时间映射
# 注: segments 是 [起, 止] 成对出现的, 必须整体替换,
# 否则只换第一个日期会得到 "valid: [2017-01-03, 2016-12-31]" 这种倒置区间.
TIME_MAP = {
    "2008-01-01": "2010-01-04",  # 数据集起点
    "2014-12-31": "2016-12-30",  # 训练段终点
    "2015-01-01": "2017-01-03",  # 验证段起点
    "2016-12-31": "2019-12-31",  # 验证段终点
    "2017-01-01": "2020-01-02",  # 测试/回测段起点
    "2020-08-01": "2026-11-17",  # 数据集终点
}

# segments 直接给出目标区间, 避免逐个日期替换带来的链式冲突
SEGMENT_MAP = {
    "train": ("2010-01-04", "2016-12-30"),
    "valid": ("2017-01-03", "2019-12-31"),
    "test": ("2020-01-02", "2026-11-17"),
}

# 股票池 -> 基准指数, 保持两者一致
MARKET_BENCH = {
    "csi300": "SH000300",
    "csi500": "SH000905",
    "csi100": "SH000852",
}


def _adapt_hardware(text: str, num_threads: int, device: str = "cpu") -> str:
    """把官方配置里的 GPU / 硬编码线程数改成本机可跑的值.

    device="cpu": 本机无 NVIDIA 显卡时用
      - torch 系的 `GPU: 0` 在无 NVIDIA 显卡的机器上会找不到设备, qlib 用 -1 表示纯 CPU.
      - CatBoost 的 `bootstrap_type: Poisson` 仅支持 GPU, CPU 上会直接抛
        `CatBoostError: poisson bootstrap is not supported on CPU`.
        换成 CPU 默认的 Bayesian 也不行 —— Bayesian 不接受 `subsample` 参数,
        而官方配置里同时设了 subsample, 因此改用 Bernoulli(同样支持 subsample).
      - 官方配置里 n_jobs / nthread / thread_count 都写死成 20, 超过本机核数反而更慢.

    device="gpu": 有 NVIDIA 显卡时用, 官方参数本身适配 GPU, 只把线程数收敛到本机核数,
      并保留 Poisson bootstrap(它比 Bernoulli 更强).
    """
    if device == "gpu":
        for key in ("n_jobs", "nthread", "thread_count", "num_workers"):
            text = re.sub(rf"(\b{key}:\s*)\d+", rf"\g<1>{num_threads}", text)
        return text

    text = re.sub(r"bootstrap_type:\s*Poisson", "bootstrap_type: Bernoulli", text)
    text = re.sub(r"(\bGPU:\s*)0", r"\g<1>-1", text)
    for key in ("n_jobs", "nthread", "thread_count", "num_workers"):
        text = re.sub(rf"(\b{key}:\s*)\d+", rf"\g<1>{num_threads}", text)
    return text


def adapt(
    text: str,
    provider_uri: str,
    num_threads: int,
    reduce_epochs: int = 0,
    device: str = "cpu",
    time_split: str = "local",
) -> str:
    # 1) 数据集路径
    text = re.sub(
        r'provider_uri:\s*"[^"]*"',
        f'provider_uri: "{provider_uri}"',
        text,
    )

    # 2) 时间划分: 按 key 精确定位, 避免误伤其它同名字段
    # time_split="official" 时跳过, 保持官方 YAML 的 2008~2020 原始划分,
    # 配合官方 cn_data 数据集可直接复现官方 README 的数字.
    if time_split != "official":
        for old, new in TIME_MAP.items():
            # 形如 "start_time: 2008-01-01" / "train: [2008-01-01, 2014-12-31]"
            text = re.sub(
                rf"(\bstart_time:\s*){re.escape(old)}",
                rf"\g<1>{new}",
                text,
            )
            text = re.sub(
                rf"(\bend_time:\s*){re.escape(old)}",
                rf"\g<1>{new}",
                text,
            )
            text = re.sub(
                rf"(\bfit_start_time:\s*){re.escape(old)}",
                rf"\g<1>{new}",
                text,
            )
            text = re.sub(
                rf"(\bfit_end_time:\s*){re.escape(old)}",
                rf"\g<1>{new}",
                text,
            )

        # 2b) segments: 成对区间整体替换
        for key, (seg_start, seg_end) in SEGMENT_MAP.items():
            text = re.sub(
                rf"(\b{key}:\s*)\[[^\]]*\]",
                rf"\g<1>[{seg_start}, {seg_end}]",
                text,
            )

    # 3) 线程数
    text = re.sub(r"num_threads:\s*\d+", f"num_threads: {num_threads}", text)

    # 4) 硬件相关参数(GPU / bootstrap / 线程数)
    text = _adapt_hardware(text, num_threads, device)

    # 5) epoch 缩减: torch 系时序模型官方配 200 epoch, 单 epoch 在 CPU 上要十几分钟,
    #    全量跑不现实. 这里只压缩训练轮数, 并同步收紧 early_stop.
    if reduce_epochs:
        def _cap(m):
            val = int(m.group(2))
            return f"{m.group(1)}{min(val, reduce_epochs)}"

        text = re.sub(r"(\bn_epochs:\s*)(\d+)", _cap, text)
        text = re.sub(r"(\bearly_stop:\s*)(\d+)", lambda m: f"{m.group(1)}{min(int(m.group(2)), 5)}", text)

    return text


def main() -> int:
    ap = argparse.ArgumentParser(description="适配 qlib 官方 workflow YAML 到本地数据集")
    ap.add_argument("--src", required=True, help="官方 YAML 路径")
    ap.add_argument("--dst", required=True, help="输出 YAML 路径")
    ap.add_argument("--provider-uri", default="~/.qlib/qlib_data/cn_data_akshare")
    ap.add_argument("--num-threads", type=int, default=8)
    ap.add_argument("--market", default="", help="覆盖股票池(csi300/csi500/all)")
    ap.add_argument(
        "--reduce-epochs",
        type=int,
        default=0,
        help="把 n_epochs 压到不超过该值(0 表示不限制), 用于 CPU 上跑时序模型",
    )
    ap.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="cpu: 关闭 GPU 并把 CatBoost bootstrap 换成 CPU 可用的; gpu: 保留官方 GPU 参数",
    )
    ap.add_argument(
        "--time-split",
        choices=("local", "official"),
        default="local",
        help="local: 映射到本地 akshare 数据区间(2010~2026); official: 保留官方 2008~2020 划分",
    )
    args = ap.parse_args()

    with open(args.src) as f:
        text = f.read()

    out = adapt(
        text, args.provider_uri, args.num_threads, args.reduce_epochs, args.device, args.time_split
    )

    if args.market:
        # 注意: 必须保留 `&market` / `&benchmark` 锚点本身, 只改锚点值.
        # 若把整行改成 `market: csi300`, 锚点定义就没了, 后面 `instruments: *market`
        # 会变成未定义别名而报 ComposerError.
        out = re.sub(
            r"^market:\s*&market\s+\S+",
            f"market: &market {args.market}",
            out,
            flags=re.M,
        )
        bench = MARKET_BENCH.get(args.market)
        if bench:
            out = re.sub(
                r"^benchmark:\s*&benchmark\s+\S+",
                f"benchmark: &benchmark {bench}",
                out,
                flags=re.M,
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    with open(args.dst, "w") as f:
        f.write(out)

    print(f"已生成: {args.dst}")
    # 回显关键行, 便于确认替换生效
    for line in out.splitlines():
        s = line.strip()
        if s.startswith(("provider_uri", "market:", "instruments:", "start_time", "end_time",
                         "fit_start_time", "fit_end_time", "train:", "valid:", "test:", "num_threads")):
            print(f"    {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
