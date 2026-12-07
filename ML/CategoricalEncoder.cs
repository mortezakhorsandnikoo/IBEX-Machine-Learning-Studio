using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;

namespace ArchiAI.ML
{
    public enum CategoryEncoding { Label, Ordinal, OneHot }

    public sealed class CategoryEncodeResult
    {
        public string[] Headers { get; set; }
        public string[][] Rows { get; set; }
        // Label / Ordinal: column name -> category -> code.
        public Dictionary<string, Dictionary<string, int>> CodeMaps { get; } = new(StringComparer.OrdinalIgnoreCase);
        // One-hot: source column -> (new column, category) pairs, in output order.
        public Dictionary<string, List<(string Column, string Category)>> OneHot { get; } = new(StringComparer.OrdinalIgnoreCase);
    }

    // Ordinal (user-defined order) and one-hot encoding of categorical columns.
    // Label encoding stays in PreprocessingEngine.LabelEncode.
    public static class CategoricalEncoder
    {
        // Distinct non-blank values of a column, alphabetical (the label-encoder order).
        public static List<string> Categories(string[][] rows, int col)
        {
            var seen = new HashSet<string>(StringComparer.Ordinal);
            var list = new List<string>();
            foreach (var r in rows)
            {
                string v = col < r.Length ? r[col]?.Trim() : null;
                if (!string.IsNullOrEmpty(v) && seen.Add(v)) list.Add(v);
            }
            list.Sort(StringComparer.OrdinalIgnoreCase);
            return list;
        }

        // One line per column: "<column>: low, medium, high" (lowest code first). Values may be quoted.
        public static string FormatOrder(string column, IEnumerable<string> categories) =>
            column + ": " + string.Join(", ", categories.Select(CsvText.Quote));

        // Reads the order lines for the given columns. A line belongs to a column when it starts with "<column>:".
        public static Dictionary<string, List<string>> ParseOrder(string text, IEnumerable<string> columns)
        {
            var result = new Dictionary<string, List<string>>(StringComparer.OrdinalIgnoreCase);
            var names = columns.OrderByDescending(c => c.Length).ToList();   // longest first: "size2" before "size"
            foreach (var raw in (text ?? "").Split('\n'))
            {
                string line = raw.Trim();
                if (line.Length == 0) continue;
                string col = names.FirstOrDefault(n => line.StartsWith(n + ":", StringComparison.OrdinalIgnoreCase));
                if (col == null) continue;
                result[col] = CsvText.SplitLine(line.Substring(col.Length + 1))
                                     .Select(v => v.Trim()).Where(v => v.Length > 0).ToList();
            }
            return result;
        }

        public static CategoryEncodeResult Encode(string[] headers, string[][] rows, int[] cols, CategoryEncoding method,
                                                  IDictionary<string, List<string>> ordinalOrder = null, bool dropFirst = false)
        {
            if (method == CategoryEncoding.Label)
                throw new ArgumentException("Use PreprocessingEngine.LabelEncode for label encoding.");
            var selected = new HashSet<int>(cols.Where(c => c >= 0 && c < headers.Length));
            var result = new CategoryEncodeResult();

            // Category -> code (Ordinal) or category list (One-hot) for every selected column.
            var codes = new Dictionary<int, Dictionary<string, int>>();
            var oneHotCats = new Dictionary<int, List<string>>();
            foreach (int j in selected.OrderBy(j => j))
            {
                var cats = Categories(rows, j);
                if (method == CategoryEncoding.Ordinal)
                {
                    if (ordinalOrder == null || !ordinalOrder.TryGetValue(headers[j], out var order) || order.Count == 0)
                        throw new ArgumentException($"Write the order of \"{headers[j]}\" (one line: {headers[j]}: low, medium, high).");
                    var map = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
                    foreach (var v in order) if (!map.ContainsKey(v)) map[v] = map.Count;
                    var missing = cats.Where(c => !map.ContainsKey(c)).ToList();
                    if (missing.Count > 0)
                        throw new ArgumentException($"The order of \"{headers[j]}\" is missing: {string.Join(", ", missing)}.");
                    codes[j] = map;
                    result.CodeMaps[headers[j]] = cats.ToDictionary(c => c, c => map[c]);
                }
                else
                {
                    oneHotCats[j] = dropFirst && cats.Count > 1 ? cats.Skip(1).ToList() : cats;
                }
            }

            // New header row (one-hot columns replace their source column in place).
            var used = new HashSet<string>(headers.Where((h, j) => !oneHotCats.ContainsKey(j)), StringComparer.OrdinalIgnoreCase);
            var newHeaders = new List<string>();
            for (int j = 0; j < headers.Length; j++)
            {
                if (!oneHotCats.TryGetValue(j, out var cats)) { newHeaders.Add(headers[j]); continue; }
                var list = new List<(string, string)>();
                foreach (var c in cats)
                {
                    string name = headers[j] + "_" + SafeName(c);
                    string unique = name;
                    for (int k = 2; !used.Add(unique); k++) unique = name + "_" + k;
                    newHeaders.Add(unique);
                    list.Add((unique, c));
                }
                result.OneHot[headers[j]] = list;
            }

            var newRows = new string[rows.Length][];
            for (int i = 0; i < rows.Length; i++)
            {
                var r = rows[i];
                var outRow = new List<string>(newHeaders.Count);
                for (int j = 0; j < headers.Length; j++)
                {
                    string v = j < r.Length ? r[j]?.Trim() ?? "" : "";
                    if (codes.TryGetValue(j, out var map))
                        outRow.Add(v.Length == 0 ? "" : map[v].ToString(CultureInfo.InvariantCulture));   // blank stays missing
                    else if (oneHotCats.TryGetValue(j, out var cats))
                        foreach (var c in cats)
                            outRow.Add(v.Length == 0 ? "" : string.Equals(v, c, StringComparison.Ordinal) ? "1" : "0");
                    else
                        outRow.Add(j < r.Length ? r[j] : "");
                }
                newRows[i] = outRow.ToArray();
            }
            result.Headers = newHeaders.ToArray();
            result.Rows = newRows;
            return result;
        }

        // Letters, digits and '_' only: column names are used as data-binding paths in the previews.
        private static string SafeName(string value)
        {
            var sb = new StringBuilder();
            foreach (char ch in value)
                if (char.IsLetterOrDigit(ch)) sb.Append(ch);
                else if (sb.Length == 0 || sb[sb.Length - 1] != '_') sb.Append('_');
            string s = sb.ToString().Trim('_');
            return s.Length == 0 ? "blank" : s;
        }
    }
}
