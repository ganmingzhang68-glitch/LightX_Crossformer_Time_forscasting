"""CPU-only input checks. No production data or network needed."""
import unittest

import numpy as np
import pandas as pd

from example import synthetic
from forecast import prepare, TARGETS, verify_weights


class InputChecks(unittest.TestCase):
    def test_weights(self):
        verify_weights()

    def test_order_and_no_target_fill(self):
        x = synthetic()
        x.loc[143, TARGETS] = np.nan
        x.loc[142:, "风频(Hz)"] = np.nan
        y = prepare(x, 72)
        self.assertEqual(len(y), 72)
        self.assertTrue(y.iloc[-1][TARGETS].isna().all())
        self.assertEqual(y.iloc[-1]["风频(Hz)"], x.iloc[141]["风频(Hz)"])
        self.assertEqual(y.timestamp.iloc[-1], x.timestamp.iloc[-1])

    def test_invalid_histories(self):
        x = synthetic()
        for bad in [x.iloc[:71], x.drop(index=115), x.iloc[::-1],
                    x.assign(item_id=np.arange(len(x))),
                    x.assign(timestamp=x.timestamp + pd.Timedelta(minutes=1))]:
            with self.assertRaises(ValueError):
                prepare(bad, 72)
        for col, val in [("打印层", 0), ("打印层", 10), ("打印层", np.nan),
                         ("风速(m/s)", np.inf)]:
            bad = x.copy()
            bad.loc[130, col] = val
            with self.assertRaises(ValueError):
                prepare(bad, 72)
        x[TARGETS[0]] = -1
        with self.assertRaises(ValueError):
            prepare(x, 72)


if __name__ == "__main__":
    unittest.main()
