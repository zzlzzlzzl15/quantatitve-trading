
"""随机信号记录器 —— 用于 S19 的随机对照。

逻辑与 qlib 的 SignalRecord 完全一致, 只是把模型预测换成**随机数**
(每个截面独立均匀分布, 与真实 pred 的 rank-like 分布形态一致)。

⚠️ 本模块是 qlib.workflow.record_temp 的**替代品** —— YAML 里的
   `module_path` 整个换成了这里, 所以必须把用到的其它 record 类
   (SigAnaRecord 等) 也一并导出, 否则 qlib 找不到。
"""
import numpy as np
import pandas as pd

# 重新导出 qlib 的全部 record 类, 只覆盖 SignalRecord
from qlib.workflow.record_temp import *  # noqa: F401,F403
from qlib.workflow.record_temp import SignalRecord


class RandomSignalRecord(SignalRecord):
    """用随机数替代模型预测。"""

    def generate(self, **kwargs):
        pred = self.model.predict(self.dataset)
        rng = np.random.default_rng(20241209)
        if isinstance(pred, pd.Series):
            rand = pd.Series(rng.random(len(pred)), index=pred.index,
                             name=pred.name)
        else:
            rand = pd.DataFrame(rng.random(pred.shape),
                                index=pred.index, columns=pred.columns)
        self.save(**{"pred.pkl": rand})
