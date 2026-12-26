import unittest
import app as a


class Tests(unittest.TestCase):
    def test_regression(self):
        m = a.LinearModel().fit([[0, 1], [1, 1]], [1, 3])
        self.assertAlmostEqual(m.predict([[2, 1]])[0], 5)
        self.assertLess(m.history[-1], m.history[0])

    def test_binary(self):
        m = a.LinearModel(True).fit([[-1], [1]], [0, 1])
        self.assertGreater(m.predict([[3]])[0], .99)
        with self.assertRaises(ValueError):
            m.fit([[1]], [2])

    def test_extreme(self):
        self.assertEqual(a.sigmoid(-1000.), 0)
