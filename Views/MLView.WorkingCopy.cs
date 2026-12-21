using System;
using System.IO;

namespace ArchiAI.Views
{
    // Every change made on the Prepare data page (remove columns or rows, encode, fill missing values, ...)
    // is saved into ONE working copy next to the imported file, "<name>_edited.csv", which is overwritten
    // each time. Before, every step wrote a new file (data_columns.csv, data_columns_columns.csv, ...).
    // The imported file itself is never changed, so no separate backup copy is needed.
    public partial class MLView
    {
        private const string WorkingCopySuffix = "_edited";

        private string WorkingCopyPath()
        {
            string source = string.IsNullOrEmpty(_importedPath) ? _loadedCsvPath : _importedPath;
            string name = Path.GetFileNameWithoutExtension(source);
            string path = Path.Combine(Path.GetDirectoryName(source) ?? "", name + WorkingCopySuffix + ".csv");
            try
            {
                using (File.Open(path, FileMode.OpenOrCreate, FileAccess.Write)) { }
                return path;
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException || ex is IOException)
            {
                // Folder is read-only (or the file is open elsewhere): keep the working copy in the temp folder.
                string temp = Path.Combine(Path.GetTempPath(), "IBEX-MLStudio");
                Directory.CreateDirectory(temp);
                return Path.Combine(temp, name + WorkingCopySuffix + ".csv");
            }
        }
    }
}
