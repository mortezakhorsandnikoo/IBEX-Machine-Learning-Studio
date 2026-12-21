using ArchiAI.ML;
using System.Collections.Generic;
using System.Linq;

namespace ArchiAI.Views
{
    public partial class MLView
    {
        private readonly List<PreprocessingStep> _preprocessingSteps = new();
        private PredictionRecipe _advPipeline;
        private PredictionRecipe _clustPipeline;
        private PredictionRecipe CapturePredictionRecipe(int target) => PredictionRecipe.Create(
            _dataset.Headers.Where((_, i) => i != target).ToArray(),
            target < 0 ? null : _dataset.Headers[target], _preprocessingSteps);

        // Recipe for a model that ran its own PCA (fitted on its training rows): raw features -> PCs -> model.
        // Power transforms (λ from the training rows) come first: raw features -> power -> PCs -> model.
        private PredictionRecipe PipelineWith(int target, FittedTrainPrep prep) => prep?.Pca == null && prep?.Power == null
            ? CapturePredictionRecipe(target)
            : PredictionRecipe.Create(prep.FeatureNames, target < 0 ? null : _dataset.Headers[target],
                _preprocessingSteps.Concat(new[] { prep.Power, prep.Pca }.Where(s => s != null)));
    }
}
