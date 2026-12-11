using System;
using System.Collections.Generic;
using System.Linq;

namespace ArchiAI.ML
{
    // Columns taken out of the prepared data (for example a class label removed in Preprocessing).
    // Their values are kept aside, one per data line of the current prepared file, and are never
    // given to a model. Clustering can compare its groups with them (purity).
    public sealed class HeldOutColumns
    {
        private readonly List<(string Name, string[] Values, bool ByUser)> _columns = new();

        public int Count => _columns.Count;
        public string[] Names => _columns.Select(c => c.Name).ToArray();
        // The column the user removed most recently (null when every kept column was dropped automatically).
        public string LastRemovedByUser => _columns.LastOrDefault(c => c.ByUser).Name;
        public bool Contains(string name) => _columns.Any(c => string.Equals(c.Name, name, StringComparison.OrdinalIgnoreCase));

        // Row number in the imported file (1 = first data line) of each data line of the current prepared
        // file, so rows can be traced back after rows were removed. Null until StartOriginalRows.
        private int[] _origin;

        public void Clear() { _columns.Clear(); _origin = null; }

        public void StartOriginalRows(int lineCount) => _origin = Enumerable.Range(1, lineCount).ToArray();

        // Original file row numbers aligned with ds.Rows / ds.RawRows (0 where unknown); null when not tracked.
        public int[] OriginalRowsForRows(MLDataset ds) => PickOrigin(ds?.RowLine, ds?.RowCount ?? 0);
        public int[] OriginalRowsForRawRows(MLDataset ds) => PickOrigin(ds?.RawLine, ds?.RawRows?.Length ?? 0);

        private int[] PickOrigin(int[] lines, int n)
        {
            if (_origin == null || lines == null || lines.Length != n) return null;
            return lines.Select(l => l >= 0 && l < _origin.Length ? _origin[l] : 0).ToArray();
        }

        // `valuesPerLine[i]` belongs to data line i of the current prepared file. A column with the
        // same name replaces the older one and moves to the end (most recent). `removedByUser` is
        // false for text columns that a numeric-only step dropped on its own.
        public void Add(string name, string[] valuesPerLine, bool removedByUser)
        {
            if (string.IsNullOrWhiteSpace(name) || valuesPerLine == null) return;
            bool wasByUser = _columns.Any(c => c.ByUser && string.Equals(c.Name, name, StringComparison.OrdinalIgnoreCase));
            _columns.RemoveAll(c => string.Equals(c.Name, name, StringComparison.OrdinalIgnoreCase));
            _columns.Add((name, valuesPerLine, removedByUser || wasByUser));
        }

        // A preprocessing step wrote a new file: new data line i came from old data line newToOld[i]
        // (-1 = no old line). Values follow their rows; rows that were removed drop their values.
        public void Remap(int[] newToOld)
        {
            if (newToOld == null) return;
            if (_origin != null)
                _origin = newToOld.Select(o => o >= 0 && o < _origin.Length ? _origin[o] : 0).ToArray();
            for (int c = 0; c < _columns.Count; c++)
            {
                var old = _columns[c].Values;
                var moved = new string[newToOld.Length];
                for (int i = 0; i < newToOld.Length; i++)
                {
                    int o = newToOld[i];
                    moved[i] = o >= 0 && o < old.Length ? old[o] : null;
                }
                _columns[c] = (_columns[c].Name, moved, _columns[c].ByUser);
            }
        }

        // Keeps every text column of `ds` that the new file will not contain (numeric-only steps such as
        // Normalize, anomaly removal and PCA write numeric columns only), before Remap is called.
        public void AddDroppedTextColumns(MLDataset ds, int lineCount)
        {
            if (ds?.Quality?.TextColumns == null || ds.RawRows == null || ds.RawLine == null) return;
            foreach (int j in ds.Quality.TextColumns)
            {
                if (j < 0 || j >= ds.AllHeaders.Length) continue;
                var values = new string[lineCount];
                for (int r = 0; r < ds.RawRows.Length; r++)
                {
                    int line = ds.RawLine[r];
                    if (line >= 0 && line < lineCount) values[line] = ds.RawRows[r][j];
                }
                Add(ds.AllHeaders[j], values, removedByUser: false);
            }
        }

        // Values aligned with ds.Rows (numeric models) or ds.RawRows (K-Modes); null where unknown.
        public string[] ForRows(MLDataset ds, string name) => Pick(name, ds?.RowLine, ds?.RowCount ?? 0);
        public string[] ForRawRows(MLDataset ds, string name) => Pick(name, ds?.RawLine, ds?.RawRows?.Length ?? 0);

        private string[] Pick(string name, int[] lines, int n)
        {
            int c = _columns.FindIndex(col => string.Equals(col.Name, name, StringComparison.OrdinalIgnoreCase));
            if (c < 0 || lines == null || lines.Length != n) return null;
            var values = _columns[c].Values;
            return lines.Select(l => l >= 0 && l < values.Length ? values[l] : null).ToArray();
        }
    }
}
