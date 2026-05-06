import torch
import torch.distributions as dist
import numpy as np

import tqdm.auto as tqdm
import time

import matplotlib.pyplot as plt
import matplotlib.gridspec as grid
from IPython.display import display, clear_output

from KalmanFilter import Kalman_Gradient, Kalman_MLE




def GelmanRubin(samples:torch.Tensor):

    n_chains = samples.shape[0]
    n_steps = samples.shape[1]

    mean_chain = samples.mean(dim=1)

    mean_total = mean_chain.mean(dim=0)

    B = n_steps / (n_chains - 1) * ((mean_chain - mean_total.unsqueeze(0))**2).sum(dim=0)

    W = samples.var(dim=1, unbiased=True).mean(dim=0)

    R = ( ((n_steps - 1) / n_steps * W) + (B / n_steps) ) / W

    return R.sqrt()


def compute_histograms(samples:torch.Tensor, n_hist:int):

    if samples.dim() == 2: samples = samples.unsqueeze(-1)
    samples = samples.permute(2, 0, 1)

    D, CHAINS, STEPS = samples.shape
    CUDA = samples.device
        
    alpha_mins = samples.reshape(D, -1).min(dim=1).values                # Legacy Naming; Change in final
    alpha_maxs = samples.reshape(D, -1).max(dim=1).values 

    hist_edges = torch.linspace(0, 1, n_hist+1)
    hist_edges = alpha_mins[:, None] + (alpha_maxs - alpha_mins)[:, None] * hist_edges
    hist_widths = hist_edges.diff()

    alpha_normalized = (samples - alpha_mins[:, None, None]) / (alpha_maxs - alpha_mins)[:, None, None]
    alpha_histid = (alpha_normalized * n_hist).int().clamp(0, n_hist-1)
    alpha_hist = torch.zeros(D, CHAINS, n_hist, device=CUDA).scatter_add(2, alpha_histid, torch.ones(D, CHAINS, STEPS, device=CUDA))

    alpha_hist_density = alpha_hist / (STEPS * hist_widths[:, None, :])
    alpha_hist_density_pooled = alpha_hist.sum(dim=1) / (CHAINS * STEPS * hist_widths)

    histogram = torch.cat([alpha_hist_density, alpha_hist_density_pooled[:, None, :]], dim=1)

    hist_coords = (hist_edges[:, :-1] + hist_widths * 0.5).unsqueeze(1).expand_as(histogram)

    return histogram.permute(0, 2, 1), hist_coords.permute(0, 2, 1)


def render_diagnostics_KalmanMALA(diag, sample_phi:torch.Tensor, sample_theta:torch.Tensor, sample_sigma:torch.Tensor,
                                  step:int, target_accept:float, n_hist:int=50, window:int=20):
    
    CHAINS, STEPS, P = sample_phi.shape
    Q = sample_theta.shape[2]
    D = P + Q
    
    sample_tau = torch.cat([sample_phi, sample_theta], dim=2)
    tau_name = []
    for d in range(P): tau_name.append(f'\N{GREEK SMALL LETTER PHI}[{d+1}]')
    for d in range(Q): tau_name.append(f'\N{GREEK SMALL LETTER THETA}[{d+1}]')


    step_range_multi = torch.arange(0, step).unsqueeze(-1).expand(step, CHAINS)
    step_range = np.arange(step+1)

    BG, TICK, SPINE = "#1a1d27", "#aab0c4", "#2e3250"

    def style(ax):
        ax.set_facecolor(BG)
        ax.tick_params(colors=TICK)
        for sp in ax.spines.values():
            sp.set_edgecolor(SPINE)

    if diag:
        fig = plt.figure(figsize=(18, 5 * (3 + D + 1)), constrained_layout=True)
        fig.patch.set_facecolor("#0e1117")


        gs = grid.GridSpec(3 + D + 1, 3, figure=fig)

        ax_time = fig.add_subplot(gs[0, :])
        ax_accept_tau = fig.add_subplot(gs[1, :])
        ax_accept_sigma = fig.add_subplot(gs[2, :])

        ax_trace_tau = [fig.add_subplot(gs[3 + d, 1:]) for d in range(D)]
        ax_hist_tau = [fig.add_subplot(gs[3 + d, 0]) for d in range(D)]
        ax_trace_sigma = fig.add_subplot(gs[-1, 1:])
        ax_hist_sigma = fig.add_subplot(gs[-1, 0])

        for ax in [ax_time, ax_accept_tau, ax_accept_sigma, ax_trace_sigma, ax_hist_sigma] + ax_trace_tau + ax_hist_tau: style(ax)
    else:
        fig = plt.figure(figsize=(18, 5 * (D + 1)), constrained_layout=True)
        fig.patch.set_facecolor("#0e1117")


        gs = grid.GridSpec(D + 1, 3, figure=fig)

        ax_trace_tau = [fig.add_subplot(gs[d, 1:]) for d in range(D)]
        ax_hist_tau = [fig.add_subplot(gs[d, 0]) for d in range(D)]
        ax_trace_sigma = fig.add_subplot(gs[-1, 1:])
        ax_hist_sigma = fig.add_subplot(gs[-1, 0])

        for ax in [ax_trace_sigma, ax_hist_sigma] + ax_trace_tau + ax_hist_tau: style(ax)



    if diag:

        # Timing
        ax_time.plot(step_range, diag['step_times'], color="#a8d8a8", linewidth=1)
        ax_time.set_title("Time per Step (s)", color='white', fontsize=10)


        # Accept Tau
        for chain in range(CHAINS):
            accepts = [acccept_tensor[chain].numpy() for acccept_tensor in diag['accept_tau']]
            accept_rate = np.convolve(accepts, np.ones(window)/window, mode='valid')
            ax_accept_tau.plot(step_range[window-1:], accept_rate, alpha=0.4, linewidth=0.8, color='#7eb8f7')

        mean_accepts = [acccept_tensor.mean().numpy() for acccept_tensor in diag['accept_tau']]
        mean_accept_rate = np.convolve(mean_accepts, np.ones(window)/window, mode='valid')
        ax_accept_tau.plot(step_range[window-1:], mean_accept_rate, color="white", linewidth=1.5, label="mean")

        if target_accept: ax_accept_tau.axhline(target_accept, color="#ff6b6b", linewidth=0.8, linestyle="--", label=f"Optimal: {target_accept}%")
        ax_accept_tau.set_ylim(0, 1)
        ax_accept_tau.set_title('Acceptance Rate for Phi and Theta', color='white', fontsize=10)


        # Accept Sigma
        for chain in range(CHAINS):
            accepts = [acccept_tensor[chain].numpy() for acccept_tensor in diag['accept_sigma']]
            accept_rate = np.convolve(accepts, np.ones(window)/window, mode='valid')
            ax_accept_sigma.plot(step_range[window-1:], accept_rate, alpha=0.4, linewidth=0.8, color='#cc8cb6')

        mean_accepts = [acccept_tensor.mean().numpy() for acccept_tensor in diag['accept_sigma']]
        mean_accept_rate = np.convolve(mean_accepts, np.ones(window)/window, mode='valid')
        ax_accept_sigma.plot(step_range[window-1:], mean_accept_rate, color="white", linewidth=1.5, label="mean")

        if target_accept: ax_accept_sigma.axhline(target_accept, color="#ff6b6b", linewidth=0.8, linestyle="--", label=f"Optimal: {target_accept}%")
        ax_accept_sigma.set_ylim(0, 1)
        ax_accept_sigma.set_title('Acceptance Rate for Phi and Theta', color='white', fontsize=10)



    # Trace Plots
    
    for d, ax_trace in enumerate(ax_trace_tau): 
        ax_trace.plot(step_range_multi, sample_tau[:, :step, d].permute(1,0), alpha=0.5, linewidth=0.7)
        ax_trace.plot(step_range, sample_tau[:, :step+1, d].mean(dim=0), color='white', linewidth=1.5)
    
    ax_trace_sigma.plot(step_range_multi, sample_sigma[:, :step].permute(1,0), alpha=0.5, linewidth=0.7)
    ax_trace_sigma.plot(step_range, sample_sigma[:, :step+1].mean(dim=0), color='white', linewidth=1.5)



    # Histograms
    tau_GRStat = GelmanRubin(sample_tau[:, :step, :])
    tau_densities, tau_hist_coords = compute_histograms(sample_tau[:, :step, :], n_hist)

    for d, ax in enumerate(ax_hist_tau):
        ax.plot(tau_hist_coords[d, :, :-1], tau_densities[d, :, :-1], alpha=0.5, linewidth=0.7)
        ax.plot(tau_hist_coords[d, :, -1], tau_densities[d, :, -1], color='white', linewidth=1.5)
        ax.set_title(f'{tau_name[d]}: {tau_GRStat[d]:.3f}', color="white", fontsize=15)


    sigma_GRStat = GelmanRubin(sample_sigma[:, :step])
    sigma_densities, sigma_hist_coords = compute_histograms(sample_sigma[:, :step], n_hist)

    ax_hist_sigma.plot(sigma_hist_coords[0, :, :-1], sigma_densities[0, :, :-1], alpha=0.5, linewidth=0.7)
    ax_hist_sigma.plot(sigma_hist_coords[0, :, -1], sigma_densities[0, :, -1], color='white', linewidth=1.5)
    ax_hist_sigma.set_title(f'\N{GREEK SMALL LETTER SIGMA}: {sigma_GRStat:.3f}', color="white", fontsize=15)



    fig.suptitle(f"Bayesian Analysis of ARMA({P},{Q}) Model - Step {step}", 
                 color="white", fontsize=25, fontweight="bold")

    clear_output(wait=True)
    display(fig)
    plt.close(fig)




def calculate_posterior_logdensity(log_likelihood:torch.Tensor, tau:torch.Tensor, sigma:torch.Tensor,
                                   tau_prior:tuple, sigma_prior:tuple, tanh_reparam:bool=True):
    
    if tanh_reparam: 
        # The Constant Term -log(sigma*sqrt(2pi)) is omitted as it cancels either in calculating the gradient or the acceptance ratio
        log_prior_tau = -0.5 * (tau.tanh() - tau_prior[0]).square().sum(dim=1) / (tau_prior[1]**2)
        log_jacobian_tau = torch.log1p(-tau.tanh().square()).sum(dim=1)
        
        log_prior_sigma = -0.5 * (sigma.exp() - sigma_prior[0]).square() / (sigma_prior[1]**2)
        log_jacobian_sigma = sigma

        return log_likelihood  + log_prior_tau + log_jacobian_tau + log_prior_sigma + log_jacobian_sigma
    
    else:
        log_prior_tau = -0.5 * (tau - tau_prior[0]).square().sum(dim=1) / (tau_prior[1]**2)
        log_prior_sigma = -0.5 * (sigma - sigma_prior[0]).square() / (sigma_prior[1]**2)

        return log_likelihood  + log_prior_tau + log_prior_sigma
    
    

def MALA_step_tau_seperate(data:torch.Tensor, tau:torch.Tensor, sigma:torch.Tensor,
                           mu_tau:torch.Tensor, likelihood:torch.Tensor, posterior:torch.Tensor,

                           proposal_sigma, phi_theta_prior:tuple, sigma_prior:tuple,
                           CHAINS:int, P:int, Q:int, CUDA:torch.device,
                           tanh_reparam:bool=True):
    
    acceptance_tau = torch.zeros(CHAINS, P+Q)

    for j in range(P+Q):

        #Propose new tau_j
        tau_new = tau.clone()
        tau_new[:, j] = dist.Normal(mu_tau[:, j], proposal_sigma).sample()
        tau_new = tau_new.requires_grad_()

        #Calculate Likelihood and Posterior for expanded Parameter Tensor
        likelihood_new = Kalman_MLE(data, tau_new[:, :P], tau_new[:, P:], sigma, tanh_reparam=tanh_reparam)
        posterior_new = calculate_posterior_logdensity(likelihood_new, tau_new, sigma,
                                                       phi_theta_prior, sigma_prior)


        #Calculate mu_tau_j for next iteration
        gradient_new = torch.autograd.grad(posterior_new, tau_new, grad_outputs=torch.ones_like(posterior_new))[0]

        mu_tau_new = mu_tau[:, j].clone()
        mu_tau_new = tau_new[:, j] + 0.5 * proposal_sigma**2 * gradient_new[:, j].detach()


        #MALA step
        #Calculate if it were to accept or reject new sample
        logaccept_likelihood = posterior_new - posterior
        logaccept_transition = ((tau_new[:, j] - mu_tau[:, j]).square() - (tau[:, j] - mu_tau_new).square()) / (2 * proposal_sigma**2)

        log_accept = logaccept_likelihood + logaccept_transition
        if not tanh_reparam: log_accept = torch.where(log_accept.isnan(), -torch.inf, log_accept)

        acceptance_mask = torch.rand((CHAINS,), device=CUDA).log() <= log_accept
        acceptance_tau[:, j] = acceptance_mask.float().detach().cpu()


        #Apply Acceptance criteria
        tau[:, j] = torch.where(acceptance_mask, tau_new[:, j], tau[:, j]).detach()
        mu_tau[:, j] = torch.where(acceptance_mask, mu_tau_new, mu_tau[:, j]).detach()

        likelihood = torch.where(acceptance_mask, likelihood_new, likelihood).detach()
        posterior = torch.where(acceptance_mask, posterior_new, posterior).detach()


    return tau, mu_tau, acceptance_tau.mean(dim=1), likelihood, posterior


def MALA_step_tau(data:torch.Tensor, tau:torch.Tensor, sigma:torch.Tensor, 
                  mu_tau:torch.Tensor, likelihood:torch.Tensor, posterior:torch.Tensor,
                  
                  proposal_sigma, phi_theta_prior:tuple, sigma_prior:tuple,
                  CHAINS:int, P:int, Q:int, CUDA:torch.device,
                  tanh_reparam:bool=True):
    
    #Propose new tau
    tau_new = dist.Normal(mu_tau, proposal_sigma).sample().requires_grad_()


    #Calculate Likelihood and Posterior for expanded Parameter Tensor
    likelihood_new = Kalman_MLE(data, tau_new[:, :P], tau_new[:, P:], sigma, tanh_reparam=tanh_reparam)
    posterior_new = calculate_posterior_logdensity(likelihood_new, tau_new, sigma,
                                                   phi_theta_prior, sigma_prior)
    
    #Calculate mu_tau for the next iteration and transition likelihood
    gradient_new = torch.autograd.grad(posterior_new, tau_new, grad_outputs=torch.ones_like(posterior_new))[0]
    mu_tau_new = tau_new + 0.5 * proposal_sigma**2 * gradient_new

    #MALA step
    #Calculate if it were to accept or reject new sample
    logaccept_likelihood = posterior_new - posterior
    logaccept_transition = ( (tau_new - mu_tau).square().sum(dim=1) - (tau - mu_tau_new).square().sum(dim=1) ) / (2 * proposal_sigma**2)

    log_accept = logaccept_likelihood + logaccept_transition 
    if not tanh_reparam: log_accept = torch.where(log_accept.isnan(), -torch.inf, log_accept)

    acceptance_mask = torch.rand((CHAINS,), device=CUDA).log() <= log_accept
    acceptance_tau = acceptance_mask.float().detach().cpu()

    #Apply Acceptance criteria
    tau = torch.where(acceptance_mask.unsqueeze(-1).expand_as(tau), tau_new, tau).detach()
    mu_tau = torch.where(acceptance_mask.unsqueeze(-1).expand_as(mu_tau), mu_tau_new, mu_tau).detach()
    
    likelihood = torch.where(acceptance_mask, likelihood_new, likelihood).detach()
    posterior = torch.where(acceptance_mask, posterior_new, posterior).detach()


    return tau, mu_tau, acceptance_tau, likelihood, posterior


def MALA_step_sigma(data:torch.Tensor, tau:torch.Tensor, sigma:torch.Tensor, 
                    mu_sigma:torch.Tensor, likelihood:torch.Tensor, posterior:torch.Tensor,
                  
                    proposal_sigma, phi_theta_prior:tuple, sigma_prior:tuple,
                    CHAINS:int, P:int, Q:int, CUDA:torch.device,
                    tanh_reparam:bool=True):
    
    #Propose new tau
    sigma_new = dist.Normal(mu_sigma, proposal_sigma).sample().requires_grad_()


    #Calculate Likelihood and Posterior for expanded Parameter Tensor
    likelihood_new = Kalman_MLE(data, tau[:, :P], tau[:, P:], sigma_new, tanh_reparam=tanh_reparam)
    posterior_new = calculate_posterior_logdensity(likelihood_new, tau, sigma_new,
                                                   phi_theta_prior, sigma_prior)
    
    #Calculate mu_tau for the next iteration and transition likelihood
    gradient_new = torch.autograd.grad(posterior_new, sigma_new, grad_outputs=torch.ones_like(posterior_new))[0]
    mu_sigma_new = sigma_new + 0.5 * proposal_sigma**2 * gradient_new


    #MALA step
    #Calculate if it were to accept or reject new sample
    logaccept_likelihood = posterior_new - posterior
    logaccept_transition = ( (sigma_new - mu_sigma).square() - (sigma - mu_sigma_new).square() ) / (2 * proposal_sigma**2)
        
    log_accept = logaccept_likelihood + logaccept_transition 
    if not tanh_reparam: log_accept = torch.where(log_accept.isnan(), -torch.inf, log_accept)
        
    acceptance_mask = torch.rand((CHAINS,), device=CUDA).log() <= log_accept
    acceptance_sigma = acceptance_mask.float().detach().cpu()

    #Apply Acceptance criteria
    sigma = torch.where(acceptance_mask, sigma_new, sigma).detach()
    mu_sigma = torch.where(acceptance_mask, mu_sigma_new, mu_sigma).detach()
    
    likelihood = torch.where(acceptance_mask, likelihood_new, likelihood).detach()
    posterior = torch.where(acceptance_mask, posterior_new, posterior).detach()


    return sigma, mu_sigma, acceptance_sigma, likelihood, posterior


def MALA_step(data:torch.Tensor, tau:torch.Tensor, sigma:torch.Tensor, 
              mu_tau:torch.Tensor, mu_sigma:torch.Tensor, likelihood:torch.Tensor, posterior:torch.Tensor,
                  
              proposal_sigma, phi_theta_prior:tuple, sigma_prior:tuple,
              CHAINS:int, P:int, Q:int, CUDA:torch.device,
              tanh_reparam:bool=True, joint_sampling:bool=True):
    

    if joint_sampling:
        tau, mu_tau, acceptance_tau, likelihood, posterior = \
            MALA_step_tau(data, tau, sigma, mu_tau, likelihood, posterior, 
                          proposal_sigma, phi_theta_prior, sigma_prior,
                          CHAINS, P, Q, CUDA, tanh_reparam)
    else:
        tau, mu_tau, acceptance_tau, likelihood, posterior = \
            MALA_step_tau_seperate(data, tau, sigma, mu_tau, likelihood, posterior, 
                                   proposal_sigma, phi_theta_prior, sigma_prior,
                                   CHAINS, P, Q, CUDA, tanh_reparam)
        

    sigma, mu_sigma, acceptance_sigma, likelihood, posterior =\
        MALA_step_sigma(data, tau, sigma, mu_sigma, likelihood, posterior,
                        proposal_sigma, phi_theta_prior, sigma_prior,
                        CHAINS, P, Q, CUDA, tanh_reparam)
    
    
    return tau, sigma, mu_tau, mu_sigma, acceptance_tau, acceptance_sigma, likelihood, posterior



def ARMA_KalmanMALA(data:torch.Tensor, init_phi:torch.Tensor, init_theta:torch.Tensor, init_sigma,
                   CHAINS:int, STEPS:int, BURNIN:int, 
                   proposal_sigma, phi_theta_prior:tuple, sigma_prior:tuple,
                   adaptive_burnin:bool=False, tanh_reparam:bool=True, joint_sampling:bool=True,         #Adaptive Burnin and Joint Sampling False not implemented
                   visualization:bool=True, checkpoint_perc:float=0.1, force_cpu:bool=False):
    

    if force_cpu: CUDA = torch.device('cpu')
    else: CUDA = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data = data.to(CUDA)
    
    T = data.shape[0]
    P = init_phi.shape[0]
    Q = init_theta.shape[0]
    D = P + Q + 1


    sample_phi = torch.zeros(CHAINS, STEPS, P)
    sample_theta = torch.zeros(CHAINS, STEPS, Q)
    sample_sigma = torch.zeros(CHAINS, STEPS)
    sample_likelihood = torch.zeros(CHAINS, STEPS)


    phi = init_phi.unsqueeze(0).expand(CHAINS, P).to(CUDA)
    theta = init_theta.unsqueeze(0).expand(CHAINS, Q).to(CUDA)
    sigma = torch.full((CHAINS,), init_sigma, device=CUDA)

    tau = torch.cat([phi, theta], dim=1)

    if tanh_reparam:
        tau = tau.atanh()
        sigma = sigma.log()


    #proposal_sigma = proposal_sigma / np.sqrt(T)

    tau = tau.requires_grad_()
    sigma = sigma.requires_grad_()

    likelihood = Kalman_MLE(data, tau[:, :P], tau[:, P:], sigma, tanh_reparam=tanh_reparam)
    posterior = calculate_posterior_logdensity(likelihood, tau, sigma,
                                                phi_theta_prior, sigma_prior)

    gradient = torch.autograd.grad(posterior, [tau, sigma], grad_outputs=torch.ones_like(posterior))
    mu_tau = tau + 0.5 * proposal_sigma**2 * gradient[0]
    mu_sigma = sigma + 0.5 * proposal_sigma**2 * gradient[1]


    tau = tau.detach()
    sigma = sigma.detach()
    likelihood = likelihood.detach()
    posterior = posterior.detach()
    mu_tau = mu_tau.detach()
    mu_sigma = mu_sigma.detach()


    burnin_steps = tqdm.tqdm(range(0, BURNIN), desc="Adaptive Burnin",  position=0, leave=False)
    for _ in burnin_steps:

        tau, sigma, mu_tau, mu_sigma, acceptance_tau, acceptance_sigma, likelihood, posterior = \
            MALA_step(data, tau, sigma, mu_tau, mu_sigma, likelihood, posterior,
                      proposal_sigma, phi_theta_prior, sigma_prior, 
                      CHAINS, P, Q, CUDA, tanh_reparam, joint_sampling)
        
        if adaptive_burnin and burnin_steps >= burnin_steps//2:
            True



    if visualization:
        diag = {"accept_tau": [],      
                "accept_sigma": [],    
                "step_times": []}
        
    progress_steps = tqdm.tqdm(range(STEPS), total=STEPS, desc='Running MALA Algorithm...', position=0, leave=True)
    for step in progress_steps:

        t_start = time.perf_counter()


        tau, sigma, mu_tau, mu_sigma, acceptance_tau, acceptance_sigma, likelihood, posterior = \
            MALA_step(data, tau, sigma, mu_tau, mu_sigma, likelihood, posterior,
                      proposal_sigma, phi_theta_prior, sigma_prior, 
                      CHAINS, P, Q, CUDA, tanh_reparam, joint_sampling)


        # Save new iteration
        if tanh_reparam:
            sample_phi[:, step, :] = tau[:, :P].tanh().cpu()
            sample_theta[:, step, :] = tau[:, P:].tanh().cpu()
            sample_sigma[:, step] = sigma.exp().cpu()
        else:
            sample_phi[:, step, :] = tau[:, :P].cpu()
            sample_theta[:, step, :] = tau[:, P:].cpu()
            sample_sigma[:, step] = sigma.cpu()

        sample_likelihood[:, step] = likelihood.cpu()


        # Visualize
        if visualization: 
            diag['accept_tau'].append(acceptance_tau)
            diag['accept_sigma'].append(acceptance_sigma)
            diag['step_times'].append(time.perf_counter() - t_start)

            if step == STEPS - 1 or (step % int(np.floor(STEPS * checkpoint_perc)) == 0 and step > 0):
                render_diagnostics_KalmanMALA(diag, sample_phi, sample_theta, sample_sigma, step, None)
                display(progress_steps.container)



    return sample_likelihood, sample_phi, sample_theta, sample_sigma