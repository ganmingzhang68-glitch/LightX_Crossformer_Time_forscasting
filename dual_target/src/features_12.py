"""12 PLC channels, targets and example device partitions."""
from __future__ import annotations

# 5 个已按会议要求移除的设定值字段
REMOVED_SETPOINT_FEATURES = [
    "设反吹P(mBar)",
    "设过滤报警P(mBar)",
    "设洁净室报警P(mBar)",
    "设H13报警P(mBar)",
    "设反吹风速(m/s)",
]

# 6 个连续物理量：重采样聚合采用 mean
CONTINUOUS_FEATURES = [
    "H13压差(mBar)",
    "洁净室压力(mBar)",
    "过滤压力(mBar)",
    "管道压力(mBar)",
    "风速(m/s)",
    "风频(Hz)",
]

# 6 个状态/计数类特征：重采样聚合采用 max
STATE_FEATURES = [
    "打印层",
    "大充气运行",
    "排气运行",
    "风机运行",
    "舱压运行",
    "旋风",
]

# 12 基础红框特征
INPUT_FEATURES_12 = [
    "打印层",
    "风速(m/s)",
    "风频(Hz)",
    "大充气运行",
    "排气运行",
    "风机运行",
    "舱压运行",
    "旋风",
    "管道压力(mBar)",
    "H13压差(mBar)",
    "洁净室压力(mBar)",
    "过滤压力(mBar)",
]

# 10 纯净特征对照：剔除跨机台 100.0 满量程截断失真的管道压力与全零噪点旋风
DROPPED_NOISY_FEATURES_10F = ["管道压力(mBar)", "旋风"]
INPUT_FEATURES_10 = [f for f in INPUT_FEATURES_12 if f not in DROPPED_NOISY_FEATURES_10F]

FEATURE_SETS = {
    "12f": INPUT_FEATURES_12,
    "10f": INPUT_FEATURES_10,
}

# 物理上应为非负的连续/计数特征
PHYSICAL_NON_NEGATIVE_FEATURES = [
    "H13压差(mBar)",
    "风速(m/s)",
    "风频(Hz)",
    "打印层",
]

# 允许为正压或负压的压力特征
SIGNED_PRESSURE_FEATURES = [
    "洁净室压力(mBar)",
    "过滤压力(mBar)",
    "管道压力(mBar)",
]

# 目标定义：优先 H13 压差，同步保留洁净室压力作对照
PRIMARY_TARGET = "H13压差(mBar)"
SECONDARY_TARGET = "洁净室压力(mBar)"
OUTPUT_FEATURES = [PRIMARY_TARGET, SECONDARY_TARGET]

# Edit these example IDs and the UTC cutoff before preparing your own dataset.
EXCLUDED_FAULT_HOSTS = []
ISOLATED_TEST_HOSTS = ["test01-X450"]
TRAIN_HOSTS_X450 = ["train01-X450"]
TRAIN_HOSTS_X880 = ["train02-X880"]

TRAIN_HOSTS_ALL = TRAIN_HOSTS_X450 + TRAIN_HOSTS_X880

TRAIN_SCOPES = {
    "x450": TRAIN_HOSTS_X450,
    "fleet": TRAIN_HOSTS_ALL,
}

# 最后 30 天时间留出验证截止线（UTC，训练集窗口末端 <= cutoff，验证集输入起点 > cutoff）
VAL_CUTOFF_UTC = "2026-11-24T10:00:00"

# 评估窗口规格（10min 步长）
WINDOW_SPECS = {
    "12h_to_12h": (72, 72),
    "12h_to_24h": (72, 144),
    "24h_to_48h": (144, 288),
}

# 机型家族匹配前缀
X450_FAMILY_PREFIXES = ("X450",)
X880_FAMILY_PREFIXES = ("X880",)


def host_family(host: str) -> str:
    """返回精确机型标签（如 X450 / X450H / X450C / X880）。"""
    parts = host.split("-")
    if len(parts) >= 2:
        return parts[1]
    return "unknown"


def host_group(host: str) -> str:
    """返回大类家族标签（X450_FAMILY / X880 / other）。"""
    fam = host_family(host)
    if fam.startswith(X450_FAMILY_PREFIXES):
        return "X450_FAMILY"
    if fam.startswith(X880_FAMILY_PREFIXES):
        return "X880"
    return "other"


def observed_col_name(target: str) -> str:
    """返回原始观测掩码列名。"""
    return f"{target}__observed"
