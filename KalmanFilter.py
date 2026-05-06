# Kalman Filter Logic
# Calculates log likelihood for N sets of parameters

import torch
import torch.distributions as dist
import numpy as np

from tqdm.auto import tqdm
import time

import matplotlib.pyplot as plt
import matplotlib.gridspec as grid
from IPython.display import display, clear_output


def build_matrices(phi:torch.Tensor, theta:torch.Tensor, sigma:float):
    CUDA = phi.device

    N, P = phi.shape
    N, Q = theta.shape

    R = max(P, Q + 1)

    if R > P: phi = torch.cat([phi, torch.zeros(N, R - P, device=CUDA)], dim=1)
    F = torch.eye(R - 1, R, device=CUDA).unsqueeze(0).expand(N, R-1, R)
    F = torch.cat([phi[:, None, :], F], dim=1)

    if R > Q + 1: Z = torch.cat([torch.ones(N, 1, device=CUDA), theta, torch.zeros(N, R - Q - 1, device=CUDA)], dim=1)
    else: Z = torch.cat([torch.ones(N, 1, device=CUDA), theta], dim=1)

    S = torch.zeros(N, R, R, device=CUDA)
    S[:, 0, 0] = sigma**2

    return F, Z, S


def initialize_state_var(F:torch.Tensor, S:torch.Tensor):          #Claude
    CUDA = F.device

    N, R, _ = F.shape
    R2 = R**2

    FxF = (F.unsqueeze(2).unsqueeze(4) * F.unsqueeze(1).unsqueeze(3)).reshape(N, R2, R2)
    A = torch.eye(R2, device=CUDA).unsqueeze(0).expand(N, -1, -1) - FxF

    b = S.reshape(N, R2, 1)

    init_state_var = torch.linalg.solve(A, b)

    return init_state_var.reshape(N, R, R)



def predict_state(alpha:torch.Tensor, F:torch.Tensor): 
    return (F @ alpha.unsqueeze(-1)).squeeze(-1)

def predict_state_var(P:torch.Tensor, F:torch.Tensor, S:torch.Tensor): 
    return F.matmul(P).matmul(F.transpose(dim0=-2, dim1=-1)) + S


def Kalman_Step(y_new:torch.Tensor, state:torch.Tensor, state_var:torch.Tensor,
                F:torch.Tensor, Z:torch.Tensor, S:torch.Tensor):
                
    
    N, R = state.shape
    
    state_pred = (F @ state.unsqueeze(-1)).squeeze(-1)
    state_var_pred = F @ state_var @ F.transpose(dim0=-2, dim1=-1) + S


    innovation = y_new - (Z * state_pred).sum(dim=1)
    state_var_pred_times_Z = (state_var_pred @ Z.unsqueeze(-1)).squeeze(-1)
    innovation_var = (state_var_pred_times_Z * Z).sum(1)

    partial_log_likelihood = - 0.5 * (innovation_var.log() + innovation ** 2 / innovation_var)


    kalman_gain = state_var_pred_times_Z / innovation_var.unsqueeze(-1)

    state_post = state_pred + kalman_gain * innovation.unsqueeze(-1)
    
    state_var_adjustment = torch.eye(R, device=state_var.device).unsqueeze(0).expand(N, R, R) - kalman_gain.unsqueeze(-1) @ Z.unsqueeze(1)
    state_var_post = state_var_adjustment @ state_var_pred
    

    return state_post, state_var_post, partial_log_likelihood




def Kalman_MLE(data:torch.Tensor, phi:torch.Tensor, theta:torch.Tensor, sigma:torch.Tensor, 
               adaptive_init:bool=False, tanh_reparam:bool=False, 
               force_cpu:bool=False):

    if force_cpu: CUDA = torch.device('cpu')
    else: CUDA = torch.device('cuda' if torch.cuda.is_available() else 'cpu')     


    data = data.to(CUDA)
    phi = phi.to(CUDA)
    theta = theta.to(CUDA)
    sigma = sigma.to(CUDA)

    if tanh_reparam:
        phi = phi.tanh()
        theta = theta.tanh()
        sigma = sigma.exp()
    
    F, Z, S = build_matrices(phi, theta, sigma)


    T = data.shape[0]
    N, P = phi.shape
    Q = theta.shape[1]
    R = Z.shape[1]

    log_likelihood = (-0.5 * T * torch.full((N,), 2 * torch.pi).log()).to(CUDA)


    #Initial State
    state = torch.zeros(N, R, device=CUDA)

    if adaptive_init: state_var = initialize_state_var(F, S)         # Currently slightly broken
    else: state_var = torch.eye(R, R, device=CUDA).unsqueeze(0).expand(N, R, R) * 1e3


    # Kalman Loop
    for t in tqdm(range(T), total=T, desc='Running Kalman Filter...', leave=False):
        state, state_var, partial_log_likelihood = Kalman_Step(data[t].expand(N), state, state_var, F, Z, S)

        log_likelihood = log_likelihood + partial_log_likelihood


    return log_likelihood




def Kalman_Gradient_Numeric(data:torch.Tensor, phi:torch.Tensor, theta:torch.Tensor, sigma:torch.Tensor, 
                    h=1e-4, normalize:bool=False, 
                    calculate_likelihood:bool=True, tanh_reparam:bool=False,
                    force_cpu:bool=False): 

    if force_cpu: CUDA = torch.device('cpu')
    else: CUDA = torch.device('cuda' if torch.cuda.is_available() else 'cpu')     

    T = data.shape[0]
    N, P = phi.shape
    Q = theta.shape[1]

    D = P + Q + 1


    params = torch.cat([phi, theta, sigma.unsqueeze(1)], dim=1).to(CUDA)     #Claude

    perturb = torch.cat([torch.eye(D, device=CUDA),-torch.eye(D, device=CUDA)],dim=0) * h
    params_perturbed = params.unsqueeze(1) + perturb
    if calculate_likelihood: params_perturbed = torch.cat([params_perturbed, params.unsqueeze(1)], dim=1)

    params_perturbed = params_perturbed.reshape(-1, D)

    
    phi_all = params_perturbed[:, :P]
    theta_all = params_perturbed[:, P:-1]
    sigma_all = params_perturbed[:, -1]


    loglikelihood_all = Kalman_MLE(data, phi_all, theta_all, sigma_all, 
                                   tanh_reparam=tanh_reparam, force_cpu=force_cpu)
    loglikelihood_all = loglikelihood_all.reshape(N, -1)


    if calculate_likelihood: loglikelihood = loglikelihood_all[:, -1]


    loglikelihood_plush = loglikelihood_all[:, :D]
    loglikelihood_minsh = loglikelihood_all[:, D:2*D]
    gradient = (loglikelihood_plush - loglikelihood_minsh) / (2 * h * T)

    if normalize: gradient = gradient / gradient.square().sum(dim=1).sqrt().clamp(1e-8).unsqueeze(-1)


    if calculate_likelihood: return loglikelihood, gradient
    else: return gradient



def Kalman_Gradient(data:torch.Tensor, phi:torch.Tensor, theta:torch.Tensor, sigma:torch.Tensor, 
                    h=1e-4, normalize:bool=False, 
                    calculate_likelihood:bool=True, tanh_reparam:bool=False,
                    force_cpu:bool=False): 

    if force_cpu: CUDA = torch.device('cpu')
    else: CUDA = torch.device('cuda' if torch.cuda.is_available() else 'cpu')     

    T = data.shape[0]
    N, P = phi.shape
    Q = theta.shape[1]


    phi = phi.requires_grad_()
    theta = theta.requires_grad_()
    sigma = sigma.requires_grad_()


    loglikelihood = Kalman_MLE(data, phi, theta, sigma, 
                                   tanh_reparam=tanh_reparam, force_cpu=force_cpu)
    

    gradient = torch.autograd.grad(loglikelihood, [phi, theta, sigma], grad_outputs=torch.ones_like(loglikelihood))
    gradient = torch.concat([gradient[0], gradient[1], gradient[2].unsqueeze(1)], dim=1)

    if normalize: gradient = gradient / gradient.square().sum(dim=1).sqrt().clamp(1e-8).unsqueeze(-1)


    phi = phi.detach()
    theta = theta.detach()
    sigma = sigma.detach()

    if calculate_likelihood: return loglikelihood.detach(), gradient.detach()
    else: return gradient.detach()




def ARMA_KalmanDFP(data:torch.Tensor, init_phi:torch.Tensor, init_theta:torch.Tensor, init_sigma:float,
                   CHAINS:int, STEPS:int, optim_range:tuple, inital_pertubation:float, tanh_reparam:bool=True,
                   visualization:bool=True, force_cpu:bool=False):
    
    if force_cpu: CUDA = torch.device('cpu')
    else: CUDA = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    T = data.shape[0]
    P = init_phi.shape[0]
    Q = init_theta.shape[0]
    D = P + Q + 1
    OPT_SIZE = optim_range[1] - optim_range[0]


    sample_phi = torch.zeros(CHAINS, STEPS, P)
    sample_theta = torch.zeros(CHAINS, STEPS, Q)
    sample_sigma = torch.zeros(CHAINS, STEPS)
    sample_likelihood = torch.zeros(CHAINS, STEPS)


    init_phi = dist.Normal(init_phi, inital_pertubation).sample((CHAINS,))
    init_theta = dist.Normal(init_theta, inital_pertubation).sample((CHAINS,))
    init_sigma = dist.Normal(init_sigma, inital_pertubation).sample((CHAINS,))
    if tanh_reparam:   
        init_phi = init_phi.atanh()
        init_theta = init_theta.atanh()
        init_sigma = init_sigma.log()

    params = torch.cat([init_phi, init_theta, init_sigma.unsqueeze(-1)], dim=1).to(CUDA)

    Hessian = torch.eye(D, device=CUDA) * 1e-4

    optim_values = 2 ** torch.arange(optim_range[0],optim_range[1], dtype=torch.float32, device=CUDA)


    for step in tqdm(range(STEPS), total=STEPS, desc='Kalman-based Gradient Optimization'):

        gradients = Kalman_Gradient(data, params[:, :P], params[:, P:-1], params[:, -1], 
                                    calculate_likelihood=False, tanh_reparam=tanh_reparam, normalize=False, force_cpu=force_cpu)
        gradients = gradients / T

        params_possible = params[:, None, :] + optim_values[None, :, None] * gradients[:, None, :]
        params_possible = params_possible.reshape(CHAINS * OPT_SIZE, D)


        likelihood_gradientstep = Kalman_MLE(data, params_possible[:, :P], params_possible[:, P:-1], params_possible[:, -1], 
                                             tanh_reparam=tanh_reparam, force_cpu=force_cpu)
        likelihood_gradientstep = likelihood_gradientstep.reshape(CHAINS, OPT_SIZE)

        gradientstep_analysis = torch.where(torch.isnan(likelihood_gradientstep), -1e10, likelihood_gradientstep).max(dim=1)


        sample_likelihood[:, step] = gradientstep_analysis.values.cpu()


        params = params + gradients * optim_values[gradientstep_analysis.indices].unsqueeze(1)

        if tanh_reparam:
            sample_phi[:, step, :] = params[:, :P].tanh().cpu()
            sample_theta[:, step, :] = params[:, P:-1].tanh().cpu()
            sample_sigma[:, step] = params[:, -1].exp().cpu()
        else:
            sample_phi[:, step, :] = params[:, :P].cpu()
            sample_theta[:, step, :] = params[:, P:-1].cpu()
            sample_sigma[:, step] = params[:, -1].cpu()


    return sample_likelihood, sample_phi, sample_theta, sample_sigma