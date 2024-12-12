import numpy as np
from scipy.optimize import curve_fit
from sklearn.pipeline import Pipeline
import typing
from vertical_model_evaluator import VerticalModelEvaluator

class IPL(VerticalModelEvaluator):
    def __init__(self, minimal_anchor: int, final_anchor: int, surrogate_model: Pipeline, anchors, show_last_discarded=False):
        super().__init__(surrogate_model, minimal_anchor, final_anchor, show_last_discarded)
        self.anchors = anchors
        
    def inversePowerLaw(self, x, k, n):
        return k / ((x ** n) + 0.0000001)
    
    def fit(self, x, y):
        params, _ = curve_fit(self.inversePowerLaw, x, y)
        return params
    
    def evaluate_model(self, best_so_far: float, configuration: typing.Dict) -> typing.List[float]:
        inputs = []
        for anchor in self.anchors:
            copy_config = configuration.copy()
            copy_config['anchor_size'] = anchor
            inputs.append(copy_config)

        predictions = [self.surrogate_model.predict(i) for i in inputs]


        k, n = self.fit(self.anchors, predictions)

        predicted_performance = self.inversePowerLaw(self.final_anchor, k, n)

        if (best_so_far is not None) and (predicted_performance < best_so_far) :
            configuration['anchor_size'] = self.final_anchor
            full_performance = self.surrogate_model.predict(configuration)
            print(f"Predicted performance: {predicted_performance}; Actual performance: {full_performance}; Best so far: {best_so_far}")

            results = list(zip(self.anchors, predictions))
            results.append((self.final_anchor, full_performance))
            return results
        else:
            if self.show_last_discarded:
                configuration['anchor_size'] = self.final_anchor
                self.discarded_result = list((self.final_anchor, self.surrogate_model.predict(configuration)))
            return list(zip(self.anchors, predictions))
