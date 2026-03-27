#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 26 19:00:03 2026

@author: john775
"""

import numpy as np
import torch
from train_3d_autoencoder import VoxelVAE
from h5py import *
import os

def write_regions_to_h5(h5_filename, pred_id):
    """
    Write cell indices for each material region to an HDF5 file.

    For each matid = matids[i] (i = 0, 1, 2), Cell_Ids_i contains the flat
    linear indices into pred_id where pred_id equals i (the class index
    corresponding to matids[i]).  Results are stored under:
        Regions/Region_<i+1>/Cell_Ids

    Parameters
    ----------
    h5_filename : str
        Path to the output HDF5 file (opened in append mode so callers can
        store multiple samples in the same file).
    pred_id : np.ndarray, shape (D, H, W)
        Array of class indices (0 … len(matids)-1) produced by argmax of the
        VAE decoder output.
    """
    #Note this can be modifed to add regions to the database file used in pflotran instead of a per-sample file
    # Ravel in Fortran order so x varies fastest, then y, then z
    flat = pred_id.ravel(order='F')
    with File(h5_filename, 'a') as hf:
        for i, mid in enumerate(matids):
            region_name = f'layer{i + 1}'
            cell_ids = np.where(flat == i)[0]+1  # +1 for 1-based indexing
            dataset_path = f'Regions/{region_name}/Cell Ids'
            # Overwrite dataset if it already exists for this sample file
            if dataset_path in hf:
                del hf[dataset_path]
            hf.create_dataset(dataset_path, data=cell_ids)


#path to VAE model
model_path = 'gift_vae.pt'

#reference indicator simulation (used to get the x,y,z coordinates of the cells for output)
ref_npz = 'gift1_isim_1.npz'

#path to statistics of encoded sequential indicator training data
cov_path = 'latent_stats_lc1_allgift_5180_covcorr.npz'


#set the material id's
matids = [1,2,3]
id_map = {idx: mid for idx, mid in enumerate(matids)}

#load the VAE model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = VoxelVAE(in_classes=len(matids), latent_channels=1).to(device)
state = torch.load(model_path, map_location=device, weights_only=True)
model.load_state_dict(state)
model.eval()


#get the x,y,z positions from the reference training example
with np.load(ref_npz) as ref:
    x_coords = ref['x']
    y_coords = ref['y']
    z_coords = ref['z']
xyz = np.column_stack([x_coords, y_coords, z_coords])

#load the statistics of the latent space for the training data encodings
#the generated samples should have the same statistics for each of the 
#910 latent values
stats = np.load(cov_path)

#load the covariance stats
mean = stats['mean'].astype(np.float64)  # (910,)
cov = stats['cov'].astype(np.float64)    # (910,910) 

# =============================================================================
# # Numerically stable PSD projection for sampling
# evals, evecs = np.linalg.eigh(cov)
# evals_clipped = np.clip(evals, 1e-8, None)
# L = evecs @ np.diag(np.sqrt(evals_clipped))
# 
# #Sample 20 correlated latent vectors
# seed = np.random.randint(0,100)
# rng = np.random.default_rng(seed)
# z_std = rng.standard_normal((20, mean.shape[0]))
# z_samples = z_std @ L.T + mean[None, :]  # (20,910)
# 
# =============================================================================

#standard deviation of each latent variable
std = np.sqrt(np.diag(cov))

#generate a single sample that has the latent statistics of the 
#encoded training data
for i in range(1):
    
    #generate a sample in the latent space that has the same statistics as 
    #as the encoded training samples
    scl = np.random.uniform(0,1) #random scaling factor to add variability to the samples
    latent_samp = np.random.normal(mean,scl*std)
     
    #decode the latent sample
    z = latent_samp.reshape(1, 1, 13, 7, 10)     #resample to dimension required by decoder
    z_t = torch.from_numpy(z).float().to(device) #move the latent sample to device
    logits = model.decode(z_t)                   #decode the sample
    
    #generate the material ids on each cell
    pred_id = logits.argmax(dim=1).squeeze(0).cpu().numpy()  # (104,56,80)
    pred_values = np.vectorize(id_map.get)(pred_id)

    #write region cell indices to the per-sample HDF5 file
    #note this can be modifed to add regions to the database file used in pflotran 
    h5_sample_fname = f'VAE_sample_{i}_regions.h5'
    write_regions_to_h5(h5_sample_fname, pred_id)
    
    #print the sample for visualization
    out_fname = f'VAE_sample_{i}.txt'
    print(f'Saving sample {i} to {out_fname}')
    out_arr = np.column_stack([xyz, pred_values.ravel()])
    np.savetxt(out_fname,out_arr,  fmt=['%.3f','%.3f','%.3f','%d'])

#next the pflotran simulation can be run as mpirun -np <np> pflotran -pflotranin gift_fulltest_WSSE_guided_75__00000.in