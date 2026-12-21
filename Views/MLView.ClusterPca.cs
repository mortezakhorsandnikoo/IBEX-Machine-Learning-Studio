using ArchiAI.ML;
using System;
using System.Linq;

namespace ArchiAI.Views
{
    public partial class MLView
    {
        // Clustering PCA (from the PCA section of the page's TrainPrepPanel). Clustering has no test rows, so PCA is
        // fitted on all rows; the projected copy is cached so the elbow curve, dendrogram and run share it.
        private MLDataset _clustPcaSource, _clustPcaData;
        private FittedTrainPrep _clustPcaFit;
        private string _clustPcaKey;

        // The data clustering works on: the prepared dataset, or its PCA projection. K-Modes never uses PCA.
        private bool TryClustData(out MLDataset data, out FittedTrainPrep fit, out string error)
        {
            data = _dataset; fit = null; error = null;
            if (_dataset == null || CmbClustAlgo?.SelectedIndex == (int)ClustererType.KModes || ClustPrep == null) return true;
            if (!ClustPrep.TryRead(out var o, out error)) return false;
            if (!o.Active) return true;
            string key = o.PcaLabel + "|" + o.PowerLabel;
            if (!ReferenceEquals(_clustPcaSource, _dataset) || _clustPcaKey != key)
            {
                try
                {
                    var X = _dataset.Rows.Select(r => (double[])r.Clone()).ToArray();
                    var f = FittedTrainPrep.Fit(X, null, FeatureScaling.AllRows(X.Length), _dataset.Headers.ToArray(), o);
                    _clustPcaData = MLDataset.FromRows(f.FeatureNames, f.ApplyAll(X), _dataset);
                    _clustPcaFit = f; _clustPcaSource = _dataset; _clustPcaKey = key;
                }
                catch (Exception ex) { error = "PCA: " + ex.Message; return false; }
            }
            data = _clustPcaData; fit = _clustPcaFit;
            return true;
        }

        private MLDataset CurrentClustData => TryClustData(out var d, out _, out _) ? d : null;
    }
}
