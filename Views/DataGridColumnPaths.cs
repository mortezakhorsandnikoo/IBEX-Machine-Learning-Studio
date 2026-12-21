using System.Text;
using System.Windows.Controls;
using System.Windows.Data;

namespace ArchiAI.Views
{
    // WPF turns an auto-generated column's name into a binding path. Characters such as '/', '.', '(' and ')'
    // mean something in a path ("Validation / test rows", "Time (s)", "sepal.length"), so those cells came out empty.
    // Binding through the row's indexer, ["name"], reads the column by its exact name instead.
    public static class DataGridColumnPaths
    {
        public static void UseExactColumnNames(DataGrid grid)
        {
            grid.AutoGeneratingColumn -= OnAutoGeneratingColumn;
            grid.AutoGeneratingColumn += OnAutoGeneratingColumn;
        }

        private static void OnAutoGeneratingColumn(object sender, DataGridAutoGeneratingColumnEventArgs e)
        {
            if (e.Column is DataGridBoundColumn column && !string.IsNullOrEmpty(e.PropertyName))
                column.Binding = new Binding("[" + Escape(e.PropertyName) + "]");
        }

        // Inside [...] a ^ makes the next character literal.
        private static string Escape(string name)
        {
            var sb = new StringBuilder(name.Length + 4);
            foreach (char c in name)
            {
                if (c == '^' || c == ',' || c == '[' || c == ']' || c == '(' || c == ')') sb.Append('^');
                sb.Append(c);
            }
            return sb.ToString();
        }
    }
}
