namespace ArchiAI.Views
{
    public partial class MLView
    {
        private void ClearCrossValidationTables()
        {
            LinCvTable.Show(null); PolyCvTable.Show(null);
            AdvCvTable.Show(null); ClsCvTable.Show(null);
            // Tuning results belong to the old data too.
            LinTune.CancelRun(); AdvTune.CancelRun(); ClsTune.CancelRun();
            ShowTuning(LinTuneCard, null); ShowTuning(AdvTuneCard, null); ShowTuning(ClsTuneCard, null);
            ClearKnnKSearch();
            AdvScaleWarning.Visibility = System.Windows.Visibility.Collapsed;
        }

        private CrossValidationTable ActiveCrossValidationTable() => MainTabs.SelectedIndex switch
        {
            2 => CmbRegAlgo.SelectedIndex == 0 ? LinCvTable : CmbRegAlgo.SelectedIndex == 1 ? PolyCvTable : AdvCvTable,
            3 => ClsCvTable,
            _ => null
        };
    }
}
