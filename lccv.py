import logging
import numpy as np
import typing

from vertical_model_evaluator import VerticalModelEvaluator

class LCCV(VerticalModelEvaluator):
    
    @staticmethod
    def optimistic_extrapolation(
        previous_anchor: int, previous_performance: float, 
        current_anchor: int, current_performance: float, target_anchor: int
    ) -> float:
        """
        Does the optimistic performance. Since we are working with a simplified
        surrogate model, we can not measure the infimum and supremum of the
        distribution. Just calculate the slope between the points, and
        extrapolate this.

        :param previous_anchor: See name
        :param previous_performance: Performance at previous anchor
        :param current_anchor: See name
        :param current_performance: Performance at current anchor
        :param target_anchor: the anchor at which we want to have the
        optimistic extrapolation
        :return: The optimistic extrapolation of the performance
        """
        slope = (current_performance - previous_performance) / (current_anchor - previous_anchor)
        extrapolated = previous_performance + slope * (target_anchor - previous_anchor)
        return extrapolated
    
    
    def evaluate_model(self, best_so_far: typing.Optional[float], configuration: typing.Dict) -> typing.List[typing.Tuple[int, float]]:
        """
        Does a staged evaluation of the model, on increasing anchor sizes.
        Determines after the evaluation at every anchor an optimistic
        extrapolation. In case the optimistic extrapolation can not improve
        over the best so far, it stops the evaluation.
        In case the best so far is not determined (None), it evaluates
        immediately on the final anchor (determined by self.final_anchor)

        :param best_so_far: indicates which performance has been obtained so far
        :param configuration: A dictionary indicating the configuration

        :return: A tuple of the evaluations that have been done. Each element of
        the tuple consists of two elements: the anchor size and the estimated
        performance.
        """

        if best_so_far is None:
            configuration['anchor_size'] = self.final_anchor
            performance = self.surrogate_model.predict(configuration)
            return [(self.final_anchor, performance)]
        

        evals = []
        ratio = 2
        prev_anchor = None
        prev_performance = None
        current_anchor = self.minimal_anchor

        toReturn = None
        while current_anchor <= self.final_anchor:
            if prev_anchor is self.final_anchor:
                break

            configuration['anchor_size'] = current_anchor
            performance = self.surrogate_model.predict(configuration)
            evals.append((current_anchor, performance))

            if prev_anchor is not None:
                optimistic = self.optimistic_extrapolation(prev_anchor, prev_performance, current_anchor, performance, self.final_anchor)
                if optimistic >= best_so_far:
                    if not self.show_last_discarded:
                        break
                    elif toReturn is None:
                        toReturn = evals
                        evals = [toReturn[-1]]

            prev_anchor = current_anchor
            prev_performance = performance
            current_anchor = min(current_anchor * ratio, self.final_anchor)

        if self.show_last_discarded and toReturn is not None:
            self.discarded = evals
            evals = toReturn
        return evals
