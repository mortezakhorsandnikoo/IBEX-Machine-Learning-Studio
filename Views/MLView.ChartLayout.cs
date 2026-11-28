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

        private static readonly HashSet<string> ScatterCharts = new()
        {
            "TrainScatter", "TestScatter", "PcaScatterChart", "PolyScatterChart", "AdvScatter", "ClustScatter"
        };

        private void ApplyChartAspectRatios()
        {
            foreach (var chart in Descendants(this).OfType<CartesianChart>())
            {
                if (double.IsNaN(chart.Height)) continue;   // charts that fill their panel (Visualization) keep doing so
                double design = chart.Height;
                bool scatter = ScatterCharts.Contains(chart.Name);
                double ratio = scatter ? ScatterRatio : ChartRatio;
                double maxHeight = Math.Max(design * (scatter ? 1.3 : 1.5), scatter ? 380 : 320);
                // Keep the default Stretch alignment: WPF centres a stretched element once MaxWidth
                // limits it, while Center would size the chart to its (zero) desired width.
                chart.MaxWidth = maxHeight * ratio;
                chart.SizeChanged += (_, e) =>
                {
                    if (!e.WidthChanged || e.NewSize.Width < 10) return;
                    double target = Math.Clamp(e.NewSize.Width / ratio, design, maxHeight);
                    if (Math.Abs(target - chart.Height) > 1) chart.Height = target;
                };
            }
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
