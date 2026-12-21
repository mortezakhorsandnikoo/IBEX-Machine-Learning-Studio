using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace ArchiAI.ML
{
    // Finds rows that repeat an earlier row, like pandas DataFrame.duplicated(keep="first"):
    // the first copy is kept, every later copy is a duplicate.
    // Cells are compared as values, not as typed text: in number columns 1, 1.0 and 1e0 are the
    // same value; every missing marker (empty, NA, NaN, null, ?, -) counts as the same missing value;
    // text is compared after trimming spaces, optionally ignoring upper/lower case.
    public static class DuplicateRows
    {
        public sealed class Result
        {
            // 0-based positions (in the rows given to Find) of the rows that repeat an earlier row.
            public int[] Duplicates { get; init; } = Array.Empty<int>();
            // For each entry of Duplicates: 0-based position of the first copy it repeats.
            public int[] FirstCopy { get; init; } = Array.Empty<int>();
            // Number of distinct rows that occur more than once.
            public int Groups { get; init; }
            public int TotalRows { get; init; }
            public int UniqueRows => TotalRows - Duplicates.Length;
        }

        public static Result Find(IReadOnlyList<string[]> rows, bool[] textColumns, bool ignoreCase = false,
                                  IReadOnlyList<int> columns = null)
        {
            int width = textColumns?.Length ?? (rows.Count > 0 ? rows[0].Length : 0);
            var cols = columns ?? Enumerable.Range(0, width).ToArray();
            var first = new Dictionary<string, int>(StringComparer.Ordinal);
            var groups = new HashSet<int>();
            var dup = new List<int>();
            var firstOf = new List<int>();
            for (int r = 0; r < rows.Count; r++)
            {
                string key = Key(rows[r], cols, textColumns, ignoreCase);
                if (first.TryGetValue(key, out int f))
                {
                    dup.Add(r);
                    firstOf.Add(f);
                    groups.Add(f);
                }
                else first[key] = r;
            }
            return new Result { Duplicates = dup.ToArray(), FirstCopy = firstOf.ToArray(), Groups = groups.Count, TotalRows = rows.Count };
        }

        // Keeps the first copy of every row, in the original order.
        public static List<string[]> RemoveDuplicates(IReadOnlyList<string[]> rows, Result found)
        {
            var drop = new HashSet<int>(found.Duplicates);
            var kept = new List<string[]>(rows.Count - drop.Count);
            for (int r = 0; r < rows.Count; r++)
                if (!drop.Contains(r)) kept.Add(rows[r]);
            return kept;
        }

        private static string Key(string[] row, IReadOnlyList<int> cols, bool[] textColumns, bool ignoreCase)
        {
            var parts = new string[cols.Count];
            for (int k = 0; k < cols.Count; k++)
            {
                int j = cols[k];
                string v = (j < row.Length ? row[j] : "")?.Trim() ?? "";
                bool isText = textColumns != null && j < textColumns.Length && textColumns[j];
                if (CsvText.IsMissingToken(v)) parts[k] = "\u0001NA";
                else if (!isText && double.TryParse(v, NumberStyles.Any, CultureInfo.InvariantCulture, out double d))
                    parts[k] = "\u0002" + (d == 0 ? "0" : d.ToString("R", CultureInfo.InvariantCulture));
                else parts[k] = ignoreCase ? v.ToUpperInvariant() : v;
            }
            return string.Join("\u001F", parts);
        }
    }
}
