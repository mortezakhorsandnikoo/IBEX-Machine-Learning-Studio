using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;

namespace ArchiAI.ML
{
    // Small CSV helpers shared by import and preprocessing. Fields may be quoted ("12 Main St, Graz")
    // so text columns such as addresses keep their commas instead of breaking the row apart.
    public static class CsvText
    {
        public static string[] SplitLine(string line)
        {
            if (line.IndexOf('"') < 0)
                return line.Split(',').Select(v => v.Trim()).ToArray();

            var fields = new List<string>();
            var sb = new StringBuilder();
            bool quoted = false;
            for (int i = 0; i < line.Length; i++)
            {
                char c = line[i];
                if (quoted)
                {
                    if (c == '"')
                    {
                        if (i + 1 < line.Length && line[i + 1] == '"') { sb.Append('"'); i++; }
                        else quoted = false;
                    }
                    else sb.Append(c);
                }
                else if (c == '"') quoted = true;
                else if (c == ',') { fields.Add(sb.ToString().Trim()); sb.Clear(); }
                else sb.Append(c);
            }
            fields.Add(sb.ToString().Trim());
            return fields.ToArray();
        }

        // Pads short rows with empty cells and cuts long ones, so every row has `count` fields.
        public static string[] SplitLine(string line, int count)
        {
            var parts = SplitLine(line);
            if (parts.Length == count) return parts;
            var fixedRow = new string[count];
            for (int j = 0; j < count; j++) fixedRow[j] = j < parts.Length ? parts[j] : "";
            return fixedRow;
        }

        public static string Quote(string value)
        {
            value ??= "";
            if (value.IndexOfAny(new[] { ',', '"', '\r', '\n' }) < 0) return value;
            return "\"" + value.Replace("\"", "\"\"").Replace('\r', ' ').Replace('\n', ' ') + "\"";
        }

        public static string JoinLine(IEnumerable<string> fields) => string.Join(",", fields.Select(Quote));

        public static bool IsMissingToken(string value) =>
            string.IsNullOrWhiteSpace(value) || value == "-" || value == "?" ||
            value.Equals("NaN", StringComparison.OrdinalIgnoreCase) ||
            value.Equals("NA", StringComparison.OrdinalIgnoreCase) ||
            value.Equals("N/A", StringComparison.OrdinalIgnoreCase) ||
            value.Equals("null", StringComparison.OrdinalIgnoreCase);

        public static bool IsNumber(string value) =>
            double.TryParse(value, NumberStyles.Any, CultureInfo.InvariantCulture, out _);

        // A column is text when most of its filled cells are not numbers (same rule as the label encoder).
        public static bool[] DetectTextColumns(IReadOnlyList<string[]> rows, int colCount)
        {
            var text = new bool[colCount];
            for (int j = 0; j < colCount; j++)
            {
                int filled = 0, nonNumeric = 0;
                foreach (var row in rows)
                {
                    string v = j < row.Length ? row[j] : "";
                    if (IsMissingToken(v)) continue;
                    filled++;
                    if (!IsNumber(v)) nonNumeric++;
                }
                text[j] = filled > 0 && nonNumeric * 2 > filled;
            }
            return text;
        }
    }
}
