import torch
import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path
import ot

main_path_ev = Path("./output/MNIST-KMNIST-Letters-FashionMNIST-CIFARMNIST-Noise/compare/torch.float64/250123-103837_nsample=10000_avgpool_ReLU-ReLU-ReLU-ReLU-ReLU-ReLU")
experiment_paths_ev = {
    dataset: main_path_ev / f"experiment_{dataset}_orderd_list_eigenvalues.pt" for dataset in ['MNIST', 'KMNIST', 'Letters', 'FashionMNIST', 'CIFARMNIST', 'Noise']
}
nb_experiments_ev = len(experiment_paths_ev.keys())

colors = plt.cm.rainbow(torch.linspace(0, 1, nb_experiments_ev + 1))[1:]  # type: ignore

based_dataset_ev = torch.load(experiment_paths_ev["MNIST"])
based_dataset_ev = torch.stack(based_dataset_ev, dim=-1).detach().numpy()
C = based_dataset_ev.shape[-1]

for i, (dataset, path) in enumerate(experiment_paths_ev.items()):
    ordered_list_eigenvalues = torch.load(path)
    ordered_list_eigenvalues = torch.stack(ordered_list_eigenvalues, dim=-1).detach().numpy()
    distance_to_base_dataset = ot.wasserstein_1d(based_dataset_ev, ordered_list_eigenvalues) #, np.ones_like(based_dataset_ev.T) / C, np.ones_like(ordered_list_eigenvalues.T) / C, )
    # distance_to_base_dataset = ot.emd2(based_dataset_ev, ordered_list_eigenvalues, ot.dist(based_dataset_ev, ordered_list_eigenvalues, metric="euclidean")) #, np.ones_like(based_dataset_ev.T) / C, np.ones_like(ordered_list_eigenvalues.T) / C, )
    print(dataset, (distance_to_base_dataset))

