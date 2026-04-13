import torch
import torch.distributions as dist
import numpy as np

import tqdm.auto as tqdm 
import time
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from IPython.display import display, clear_output

from KalmanFilter import Kalman_MLE






def Kalman_MCMC(data:torch.Tensor, p:int, q:int,
                chains:int, steps:int, burnin:int,
                phi_sigma:float, theta_sigma:float, sigma_sigma:float,
                force_cpu:bool=False, visualization:bool=True):
    
    if force_cpu: CUDA = 'cpu'
    else: CUDA = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    T = data.shape[0]


    PHI = torch.zeros(chains, steps, p).to(CUDA)
    THETA = torch.zeros(chains, steps, q).to(CUDA)
    SIGMA = torch.zeros(chains, steps).to(CUDA)




    return PHI, THETA, SIGMA