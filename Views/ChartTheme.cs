using SkiaSharp;
using System;
using System.Linq;
using System.Windows.Media;

namespace ArchiAI.Views
{
    // One publication-style palette for every chart: navy/blue tones for data, a brick-red
    // accent for highlights (fit lines, chosen values, errors), light steel for context.
    internal static class ChartTheme
    {
        public const string NavyHex = "#22345A";     // primary series, dark end of scales
        public const string BlueHex = "#5B7DB1";     // secondary series
        public const string SteelHex = "#9DB0CF";    // light series / "before" values
        public const string PaleHex = "#E9EEF6";     // light end of sequential scales
        public const string AccentHex = "#A8432A";   // highlights: fit line, chosen k, cut line
        public const string InkHex = "#222222";      // dark points
        public const string NoiseHex = "#B8BEC6";    // DBSCAN noise, neutral

        public static readonly SKColor Navy = SKColor.Parse(NavyHex);
        public static readonly SKColor Blue = SKColor.Parse(BlueHex);
        public static readonly SKColor Steel = SKColor.Parse(SteelHex);
        public static readonly SKColor Accent = SKColor.Parse(AccentHex);
        public static readonly SKColor Ink = SKColor.Parse(InkHex);

        // UI typeface for chart text that needs real superscript digits (x², x³) and "·".
        public static readonly SKTypeface Typeface =
            SKFontManager.Default.MatchCharacter("Segoe UI", '²') ?? SKTypeface.FromFamilyName("Segoe UI") ?? SKTypeface.Default;

        // Categorical colours (clusters, pie slices, multi-series): alternating cool and warm tones
        // so neighbouring categories stay distinguishable in print.
        public static readonly string[] CategoricalHex =
        {
            NavyHex, AccentHex, BlueHex, "#C9935A", "#7F96BE", "#6E3B2C", "#3F6B8F", "#D9B48F", "#4F5D75", "#B8BEC6"
        };
        public static readonly SKColor[] Categorical = CategoricalHex.Select(SKColor.Parse).ToArray();

        // Clusters (scatter, dendrogram, profile chart, row tint): ten clearly different hues
        // (Tableau 10, last grey replaced so it is not confused with DBSCAN noise).
        public static readonly string[] ClusterHex =
        {
            "#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#B07AA1", "#EDC948", "#76B7B2", "#9C755F", "#FF9DA7", "#3B3B3B"
        };

        private static Color Wpf(string hex) => (Color)ColorConverter.ConvertFromString(hex);
        private static readonly Color NavyC = Wpf(NavyHex), AccentC = Wpf(AccentHex), PaleC = Wpf(PaleHex);
        private static readonly Color Neutral = Wpf("#F7F7F5");

        private static Color Mix(Color a, Color b, double t)
        {
            t = Math.Clamp(t, 0, 1);
            return Color.FromRgb((byte)Math.Round(a.R + (b.R - a.R) * t), (byte)Math.Round(a.G + (b.G - a.G) * t), (byte)Math.Round(a.B + (b.B - a.B) * t));
        }

        // Diverging scale for correlations: brick (−1) → warm white (0) → navy (+1).
        // Tooltip value for bar charts. LiveCharts would otherwise look the value up in the category
        // labels (value 3 -> 4th feature name, values beyond the list -> nothing).
        public static string Tip(double value) => value.ToString("G4", System.Globalization.CultureInfo.InvariantCulture);

        public static Color Diverging(double value)
        {
            value = Math.Clamp(value, -1, 1);
            return value >= 0 ? Mix(Neutral, NavyC, value) : Mix(Neutral, AccentC, -value);
        }

        // Sequential scale: pale blue (0) → navy (1).
        public static Color Sequential(double t) => Mix(PaleC, NavyC, t);

        // Sequential warm scale: warm white (0) → brick (1), for errors such as off-diagonal confusion cells.
        public static Color SequentialWarm(double t) => Mix(Neutral, AccentC, t);
    }
}
