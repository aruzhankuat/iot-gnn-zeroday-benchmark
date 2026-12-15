import unittest

import numpy as np
import pandas as pd

from benchmark import (
    load,
    splits,
    adjacency,
    prepare_graph,
    propagate,
    fit_models,
    predict,
    FEATURES
)


class Tests(unittest.TestCase):

    def test_split(self):

        df = load(None)

        for fam, tr, te in splits(df):

            self.assertFalse(

                set(tr.row_id)
                & set(te.row_id)
            )

            self.assertNotIn(

                fam,

                tr.family.values
            )

            self.assertEqual(

                set(te.family),

                {"benign", fam}
            )

            self.assertLessEqual(

                tr[tr.label == 0].timestamp.max(),

                te[te.label == 0].timestamp.min()
            )

    def test_graph(self):

        df = load(None).iloc[:1001]

        a = adjacency(df.iloc[:1000])

        self.assertTrue(

            np.allclose(

                a.toarray(),

                a.T.toarray()
            )
        )

        self.assertTrue(
            (a.diagonal() > 0).all()
        )

        x = np.arange(

            4004,

            dtype=np.float32

        ).reshape(1001, 4)

        h = propagate(

            x,

            prepare_graph(df),

            2
        )

        self.assertEqual(
            h.shape,
            x.shape
        )

        self.assertTrue(

            np.allclose(
                h[-1],
                x[-1]
            )
        )

    def test_calibration(self):

        _, tr, te = next(
            splits(load(None))
        )

        models = fit_models(tr)

        m = models["Graph-INT8"]

        before = m["sx"]

        self.assertTrue(

            np.allclose(

                m["scaler"].mean_,

                tr[FEATURES].mean()
            )
        )

        pred, _ = predict(m, te)

        self.assertEqual(
            len(pred),
            len(te)
        )

        self.assertEqual(
            before,
            m["sx"]
        )

        self.assertEqual(
            m["qw"].dtype,
            np.int8
        )


if __name__ == "__main__":

    unittest.main()
