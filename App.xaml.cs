using System;
using System.IO;
using System.Threading.Tasks;
using System.Windows;

namespace ArchiAI
{
    public partial class App : Application
    {
        // Where unexpected errors are written (also shown on screen), so a failure never closes the app silently.
        public static string ErrorLogPath => Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "IBEX.MLStudio", "error.log");

        protected override void OnStartup(StartupEventArgs e)
        {
            // An error on the UI thread (including the end of an async button handler) is shown and logged
            // instead of closing the app.
            DispatcherUnhandledException += (_, a) =>
            {
                Log(a.Exception);
                a.Handled = true;
                MessageBox.Show("Something went wrong, but your work is still open:\n\n" + a.Exception.GetBaseException().Message +
                    "\n\nDetails were saved to:\n" + ErrorLogPath, "IBEX Machine Learning Studio", MessageBoxButton.OK, MessageBoxImage.Warning);
            };
            TaskScheduler.UnobservedTaskException += (_, a) => { Log(a.Exception); a.SetObserved(); };
            AppDomain.CurrentDomain.UnhandledException += (_, a) => Log(a.ExceptionObject as Exception);
            base.OnStartup(e);
        }

        public static void Log(Exception ex)
        {
            if (ex == null) return;
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(ErrorLogPath));
                File.AppendAllText(ErrorLogPath, $"==== {DateTime.Now:yyyy-MM-dd HH:mm:ss} ====\r\n{ex}\r\n\r\n");
            }
            catch { }
        }
    }
}
