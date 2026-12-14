using System;
using System.Collections.Generic;
using System.Linq;

namespace ArchiAI.ML
{
    // Anomaly removal and PCA chosen on each model page (they replaced the old Prepare data steps).
    // Both are FITTED ON THE TRAINING ROWS ONLY:
    //   - anomaly removal drops flagged rows from the training rows; validation / test rows are never removed
    //     (a real new observation cannot be dropped either), they are only predicted;
    //   - PCA learns its means, scales and loadings from the kept training rows and projects every other row
    //     with them unchanged.
    // Under K-fold every fold repeats this on its own training part. Clustering has no test rows, so its
    // page fits PCA on all rows.
    public enum PcaChoice { Off = 0, VarianceThreshold = 1, FixedComponents = 2 }

    public sealed class TrainPrepOptions
    {
        public bool RemoveAnomalies { get; set; }
        public double AnomalyThreshold { get; set; } = 0.001;
        public PcaChoice Pca { get; set; } = PcaChoice.Off;
        public double PcaValue { get; set; } = 0.95;   // variance share (0..1) or number of components

        public bool Active => RemoveAnomalies || Pca != PcaChoice.Off;
        public static readonly TrainPrepOptions None = new TrainPrepOptions();

        public string AnomalyLabel => RemoveAnomalies ? "Remove (threshold " + AnomalyThreshold.ToString("G4", System.Globalization.CultureInfo.InvariantCulture) + ")" : "Keep";
        public string PcaLabel => Pca switch
        {
            PcaChoice.VarianceThreshold => "Keep " + (PcaValue * 100).ToString("0.#", System.Globalization.CultureInfo.InvariantCulture) + "% variance",
            PcaChoice.FixedComponents => ((int)Math.Round(PcaValue)).ToString(System.Globalization.CultureInfo.InvariantCulture) + " components",
            _ => "Off"
        };
    }

    public sealed class FittedTrainPrep
    {
        public int[] Train { get; private set; }               // training rows that are kept
        public int RemovedRows { get; private set; }            // training rows flagged as anomalies
        public PreprocessingStep Pca { get; private set; }      // null when PCA is off
        public string[] FeatureNames { get; private set; }      // model inputs after PCA (original names without PCA)
        public double VarianceRetained { get; private set; } = double.NaN;   // percent
        public int Components => Pca?.Outputs.Length ?? 0;

        public static FittedTrainPrep Identity(int[] train, string[] names) =>
            new FittedTrainPrep { Train = train, FeatureNames = names };

        // X: feature rows (all rows); y: target per row, used by the anomaly detector with the features
        // (null = features only); train: the training rows of this fit.
        public static FittedTrainPrep Fit(double[][] X, double[] y, int[] train, string[] names, TrainPrepOptions o)
        {
            if (o == null || !o.Active || X.Length == 0) return Identity(train, names);
            var fit = new FittedTrainPrep { Train = train, FeatureNames = names };
            int nf = X[0].Length;

            if (o.RemoveAnomalies && train.Length > nf + 2)
            {
                var headers = names.Concat(y != null ? new[] { "__target" } : Array.Empty<string>()).ToArray();
                var rows = train.Select(i => y != null ? X[i].Append(y[i]).ToArray() : (double[])X[i].Clone()).ToArray();
                var det = PreprocessingEngine.DetectAnomalies(MLDataset.FromRows(headers, rows), o.AnomalyThreshold);
                var flagged = new HashSet<int>(det.AnomalyIndices.Where(k => k >= 0 && k < train.Length));
                var kept = train.Where((_, k) => !flagged.Contains(k)).ToArray();
                if (kept.Length < 2)
                    throw new ArgumentException($"Anomaly removal would leave {kept.Length} training rows. Use a smaller threshold.");
                fit.RemovedRows = train.Length - kept.Length;
                fit.Train = kept;
            }

            if (o.Pca != PcaChoice.Off)
            {
                if (fit.Train.Length < 2) throw new ArgumentException("PCA needs at least two training rows.");
                var trainRows = fit.Train.Select(i => X[i]).ToArray();
                int mode = o.Pca == PcaChoice.VarianceThreshold ? 0 : 1;
                double value = o.Pca == PcaChoice.VarianceThreshold ? Math.Min(1, Math.Max(1e-6, o.PcaValue)) : Math.Max(1, Math.Round(o.PcaValue));
                var pca = PreprocessingEngine.RunPCA(MLDataset.FromRows(names, trainRows), mode, value, false);
                var step = PreprocessingStep.FromPca(pca);
                // A column that is constant on the training rows carries no variance there: give it scale 1 so a
                // different value on a test row cannot blow up (its loadings stay as fitted).
                for (int j = 0; j < step.Scales.Length; j++)
                    if (!(step.Scales[j] > 1e-8)) step.Scales[j] = 1.0;
                fit.Pca = step;
                fit.FeatureNames = step.Outputs;
                fit.VarianceRetained = pca.VarianceRetained;
            }
            return fit;
        }

        public double[] Apply(double[] x)
        {
            if (Pca == null) return x;
            var o = new double[Pca.Outputs.Length];
            for (int c = 0; c < o.Length; c++)
            {
                double s = 0;
                for (int f = 0; f < Pca.Inputs.Length; f++) s += (x[f] - Pca.Means[f]) / Pca.Scales[f] * Pca.Loadings[f][c];
                o[c] = s;
            }
            return o;
        }

        public double[][] ApplyAll(double[][] X) => Pca == null ? X : X.Select(Apply).ToArray();

        // One line for the results text, or null when nothing was done.
        public string Summary(int trainRowsBefore)
        {
            var parts = new List<string>();
            if (RemovedRows > 0 || (Train != null && trainRowsBefore != Train.Length)) parts.Add($"{RemovedRows} of {trainRowsBefore} training rows removed as anomalies");
            if (Pca != null) parts.Add($"PCA on training rows: {Components} components ({VarianceRetained:F1}% of the variance)");
            return parts.Count == 0 ? null : string.Join("; ", parts) + ".";
        }
    }

    // An advanced regression model with anomaly removal and PCA in front of it. Train() only ever receives
    // training rows, so both are fitted on them; Predict() applies the fitted PCA unchanged.
    public sealed class PreparedRegressionModel : IRegressionModel, IStandardizable
    {
        public IRegressionModel Inner { get; }
        public TrainPrepOptions Options { get; }
        public string[] InputNames { get; }
        public FittedTrainPrep Fitted { get; private set; }

        public PreparedRegressionModel(IRegressionModel inner, TrainPrepOptions options, string[] inputNames)
        { Inner = inner; Options = options; InputNames = inputNames; }

        public string Name => Inner.Name;
        public ScalingMethod Scaling
        {
            get => Inner is IStandardizable s ? s.Scaling : ScalingMethod.None;
            set { if (Inner is IStandardizable s) s.Scaling = value; }
        }
        public Dictionary<string, double> GetDefaultHyperparameters() => Inner.GetDefaultHyperparameters();
        public void SetHyperparameters(Dictionary<string, double> p) => Inner.SetHyperparameters(p);

        public void Train(Dataset data)
        {
            var X = data.X.Select(r => r.Select(v => (double)v).ToArray()).ToArray();
            var y = data.y.Select(v => (double)v).ToArray();
            Fitted = FittedTrainPrep.Fit(X, y, Enumerable.Range(0, X.Length).ToArray(), InputNames, Options);
            var rows = Fitted.Train;
            Inner.Train(new Dataset
            {
                X = rows.Select(i => Fitted.Apply(X[i]).Select(v => (float)v).ToArray()).ToArray(),
                y = rows.Select(i => data.y[i]).ToArray()
            });
        }

        public float[] Predict(float[][] X) =>
            Inner.Predict(X.Select(r => Fitted.Apply(r.Select(v => (double)v).ToArray()).Select(v => (float)v).ToArray()).ToArray());

        // Saved through Inner (with the PCA step in the prediction recipe), never as a wrapper.
        public string SaveState() => Inner.SaveState();
        public void LoadState(string state) => Inner.LoadState(state);
        public void Dispose() => Inner.Dispose();
    }
}
