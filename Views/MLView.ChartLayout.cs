using LiveChartsCore.SkiaSharpView.WPF;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;

namespace ArchiAI.Views
{
    // Keeps every chart at a publication-friendly aspect ratio instead of stretching it across a
    // whole row: the height follows the width (within limits) and very wide rows cap the width
    // and centre the chart. Exports use the on-screen size, so saved figures keep the ratio too.
    public partial class MLView
    {
        private const double ChartRatio = 1.6;     // line, bar and histogram charts (≈ 16:10)
        private const double ScatterRatio = 1.25;  // scatter / actual-vs-predicted charts (≈ 5:4)
        private const double TallRatio = 1.1;      // bar charts with long vertical labels
        private static readonly HashSet<string> TallCharts = new() { "PolyImportanceChart" };
        private const double MaxChartWidth = 960, MaxScatterWidth = 760, MinChartHeight = 150;

        private static readonly HashSet<string> ScatterCharts = new()
        {
            "TrainScatter", "TestScatter", "PcaScatterChart", "PolyScatterChart", "AdvScatter", "ClustScatter"
        };

        private void ApplyChartAspectRatios()
        {
            foreach (var chart in Descendants(this).OfType<CartesianChart>())
                HookAspectRatio(chart);
        }

        private void HookAspectRatio(CartesianChart chart)
        {
            if (double.IsNaN(chart.Height)) return;   // charts that fill their panel (Visualization) keep doing so
            bool scatter = ScatterCharts.Contains(chart.Name);
            double ratio = scatter ? ScatterRatio : TallCharts.Contains(chart.Name) ? TallRatio : ChartRatio;
            // Height always follows width (strictly proportional), so a chart grows and shrinks
            // with the window instead of jumping between a minimum and a cap. Only very wide rows
            // stop growing; the chart is then centred (WPF centres a Stretch element once
            // MaxWidth limits it; Center alignment would give the chart zero width).
            chart.MaxWidth = scatter ? MaxScatterWidth : MaxChartWidth;
            chart.SizeChanged += (_, e) =>
            {
                if (!e.WidthChanged || e.NewSize.Width < 10) return;
                double target = Math.Max(MinChartHeight, e.NewSize.Width / ratio);
                if (Math.Abs(target - chart.Height) > 1) chart.Height = target;
            };
        }

        // A LiveCharts chart that was first laid out while its panel was collapsed can stay blank when
        // the panel is shown, until the page is left and opened again. A new chart control created
        // after the panel is visible always draws, so result charts are replaced before each draw.
        private CartesianChart ChartInVisiblePanel(CartesianChart old)
        {
            if (old?.Parent is not System.Windows.Controls.Panel parent) return old;
            int index = parent.Children.IndexOf(old);
            parent.Children.RemoveAt(index);
            var chart = new CartesianChart { Name = old.Name, Height = old.Height, Margin = old.Margin };
            parent.Children.Insert(index, chart);
            HookAspectRatio(chart);
            return chart;
        }

        private static IEnumerable<DependencyObject> Descendants(DependencyObject root)
        {
            foreach (var child in LogicalTreeHelper.GetChildren(root).OfType<DependencyObject>())
            {
                yield return child;
                foreach (var d in Descendants(child)) yield return d;
            }
        }
    }
}
