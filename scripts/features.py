"""Feature contract for the 2026-11-30 new requirement.

Red boxes in the function-matrix screenshot are model inputs.
Blue boxes are model outputs (forecast targets).

The two blue targets are also marked red in the screenshot because their
history is part of the input context; in Chronos-2 they are passed as
targets, not duplicated as covariates.
"""

# Red boxes: 17 input features.
INPUT_FEATURES = [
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
    "设反吹P(mBar)",
    "设过滤报警P(mBar)",
    "设洁净室报警P(mBar)",
    "设H13报警P(mBar)",
    "设反吹风速(m/s)",
]

# Blue boxes: 2 forecast targets.
OUTPUT_FEATURES = [
    "H13压差(mBar)",
    "洁净室压力(mBar)",
]

# Inputs that are not forecast targets are past-only covariates.
COVARIATES = [name for name in INPUT_FEATURES if name not in OUTPUT_FEATURES]

# 设定值在 9/10 月缺失，仅在 11 月有记录。
SETPOINT_FEATURES = [
    "设反吹P(mBar)",
    "设过滤报警P(mBar)",
    "设洁净室报警P(mBar)",
    "设H13报警P(mBar)",
    "设反吹风速(m/s)",
]

# 显式声明状态/计数类字段：10 分钟重采样时使用 max 聚合（其余物理连续量用 mean）。
# 显式白名单避免如“旋风”这类不以“运行”结尾的状态字段被误用 mean 聚合。
STATE_FEATURES = [
    "打印层",
    "大充气运行",
    "排气运行",
    "风机运行",
    "舱压运行",
    "旋风",
]

# 外部测试隔离设备，禁止混入训练、验证与特征选择。
ISOLATED_TEST_HOSTS = ["04-X450-4"]


def observed_col_name(target: str) -> str:
    """返回目标列的原始观测掩码列名。"""
    return f"{target}__observed"


TARGET_OBSERVED_COLUMNS = [observed_col_name(name) for name in OUTPUT_FEATURES]

# Convenience aliases used in docs and scripts.
RED_BOX_FEATURES = INPUT_FEATURES
BLUE_BOX_FEATURES = OUTPUT_FEATURES
