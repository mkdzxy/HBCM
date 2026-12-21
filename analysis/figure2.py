"""Check Figure 2 panel summaries from the paper's 27 configuration records."""
import argparse
import csv
import io
import zipfile
import numpy as np
from scipy.stats import spearmanr


def panels(rows, fit):
    def values(panel, field=fit):
        return np.array([float(r[field]) for r in rows if r["panel"] == panel])
    gains = values("A", "G_panel_A")
    order = np.argsort(gains)
    g, a = gains[order], values("A")[order]
    d = values("D")
    assert len(g) == 17 and len(d) == 8 and np.all(np.diff(g) > 0)
    step = np.argmax(np.diff(a))
    return dict(A_Spearman_rho=spearmanr(g, a).statistic,
                A_linear_R_squared=np.corrcoef(g, a)[0, 1]**2,
                A_largest_step=np.diff(a)[step], A_from_G=g[step], A_to_G=g[step+1],
                BC_within_minus_between=values("B-C").item(),
                D_mean_frequency=d.mean(), D_CV_percent=100*d.std(ddof=1)/d.mean(),
                EF_strong_minus_weak=values("E-F").item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supplement", help="Supplementary_Data.zip")
    with zipfile.ZipFile(parser.parse_args().supplement) as z:
        def read(name):
            return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))
        rows = read("Figure2_Configurations.csv")
        reference = {int(r["chain"]): r for r in read("Figure2_Panels.csv")}
    assert len(rows) == len({r["configuration"] for r in rows}) == 27
    for i, key in enumerate(["original", "chain1", "chain2"]):
        print(key)
        for label, value in panels(rows, key).items():
            np.testing.assert_allclose(value, float(reference[i][label]), atol=1e-8)
            print(f"  {label} = {value:.7g}")


if __name__ == "__main__":
    main()
