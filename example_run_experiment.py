import argparse
import ConfigSpace
import logging
import matplotlib.pyplot as plt
import pandas as pd
from lccv import LCCV
from ipl import IPL
from surrogate_model import SurrogateModel
import os
import numpy as np
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_space_file', type=str, default='lcdb_config_space_knn.json')
    parser.add_argument('--configurations_performance_file', type=str, default='config_performances_dataset-6.csv')
    # max_anchor_size: connected to the configurations_performance_file. The max value upon which anchors are sampled
    parser.add_argument('--minimal_anchor', type=int, default=64)
    parser.add_argument('--max_anchor_size', type=int, default=16000)
    parser.add_argument('--num_iterations', type=int, default=50)

    return parser.parse_args()


def run(args):
    if args.configurations_performance_file == 'all':
        # list all files that start with config_performances_dataset
        files = [f for f in os.listdir('.') if os.path.isfile(f) and f.startswith('config_performances_dataset')]
        for file in files:
            args.configurations_performance_file = file
            if file.endswith('6.csv'):
                args.max_anchor_size = 16000
            elif file.endswith('11.csv'):
                args.max_anchor_size = 500
            else:
                args.max_anchor_size = 1200
            run(args)
            plt.clf()
        return
    config_space = ConfigSpace.ConfigurationSpace.from_json(args.config_space_file)
    df = pd.read_csv(args.configurations_performance_file)
    surrogate_model = SurrogateModel(config_space)
    surrogate_model.fit(df, True)
    lccv = LCCV(surrogate_model, args.minimal_anchor, args.max_anchor_size, show_last_discarded=True)
    best_so_far = None
    filename = args.configurations_performance_file.split('.')[0]

    for idx in range(args.num_iterations):
        theta_new = dict(config_space.sample_configuration())
        result = lccv.evaluate_model(best_so_far, theta_new)
        final_result = result[-1][1]
        if best_so_far is None or final_result < best_so_far:
            best_so_far = final_result
        x_values = [i[0] for i in result]
        y_values = [i[1] for i in result]
        plt.plot(x_values, y_values, "-o")

        if lccv.show_last_discarded and result[-1][0] is not lccv.final_anchor:
            x_values = [result[-1][0]] + [i[0] for i in lccv.discarded]
            y_values = [result[-1][1]] + [i[1] for i in lccv.discarded]
            plt.plot(x_values, y_values, "--", color='gray')
    plt.ylabel('Error')
    plt.xlabel('Anchor size')
    plt.title(f'LCCV {filename}')
    if lccv.show_last_discarded:
        plt.legend(['LCCV', 'Discarded'])
    else:
        plt.legend(['LCCV'])
    plt.savefig(f'lccv_{filename}.png')

    if args.max_anchor_size == 16000:
        # actual anchors in dataset: 16,23,32,45,64,91,128,181,256,362,512,724,1024,1448,2048,2896,4096,5793,8192,11585,16000
        anchors = [256,512,1024,2048,4096, 5793]
    elif args.max_anchor_size == 500:
        # actual anchors in dataset: 16,23,32,45,64,91,128,181,256,362,500
        anchors = [32, 91,128,256]
    else:
        # actual anchors in dataset: 16,23,32,45,64,91,128,181,256,362,512,724,1024,1200
        anchors = [64,128,256,512,724]

    plt.clf()

    best_so_far = None
    ipl = IPL(args.minimal_anchor, args.max_anchor_size, surrogate_model, anchors, show_last_discarded=True)
    for idx in range(args.num_iterations):
        theta_new = dict(config_space.sample_configuration())
        result = ipl.evaluate_model(best_so_far, theta_new)
        final_result = result[-1][1]
        if best_so_far is None or final_result < best_so_far:
            best_so_far = final_result
        x_values = [i[0] for i in result]
        y_values = [i[1] for i in result]
        plt.plot(x_values, y_values, "-o")

        if ipl.show_last_discarded and result[-1][0] is not ipl.final_anchor:
            x_values = [result[-1][0]] + [ipl.discarded_result[0]]
            y_values = [result[-1][1]] + [ipl.discarded_result[1]]
            plt.plot(x_values, y_values, "--", color='gray')
    plt.ylabel('Error')
    plt.xlabel('Anchor size')
    plt.title(f'IPL {filename}')
    if ipl.show_last_discarded:
        plt.legend(['IPL', 'Discarded'])
    else:
        plt.legend(['IPL'])

    plt.savefig(f'ipl_{filename}.png')



if __name__ == '__main__':
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    np.random.seed(42)
    run(parse_args())
