import numpy as np
import os

'''
# DATA UTILS
'''
def add_scaled_noise(data, std, noise_scale=0.1):
    """
    Adds Gaussian noise to the input dataset, scaled by the mean and standard deviation of the dataset.
    The noise generation can be made reproducible by specifying a seed.

    Parameters:
    - data (numpy array): The input dataset to which noise will be added.
    - noise_scale (float): The scale factor for the noise relative to the dataset's standard deviation.

    Returns:
    - noisy_data (numpy array): The dataset with added noise.
    """

    # Expand mean and std to match the shape of data
    std = np.expand_dims(std, axis=1)
    # Create a random number generator
    rng = np.random.RandomState(int(noise_scale * 100))
    
    # Generate Gaussian noise based on the computed mean and std
    noise = rng.normal(0, std * noise_scale, data.shape)
    
    # Add the scaled noise to the original data
    noisy_data = data + noise
    
    return noisy_data

# def unstride_array(strided_data):
#     shape = strided_data.shape
#     data = config.unknown*np.ones((shape[0], (1+(shape[1]//2)), shape[2], shape[3]))
#     data[:,:,config.stride:] = strided_data[:,::2][:,:,config.stride:]
#     data[:,:,:config.stride] = np.concatenate((config.unknown*np.ones((shape[0],1,config.stride,shape[3])), strided_data[:,1::2][:,:,config.stride+1:]), axis=1)
#     data = np.reshape(data, (shape[0], -1, shape[-1]))
#     return data
def remove_zero_std(data_means, data_stds, channels, columns, logger):
    for i, std in enumerate(data_stds):
        if std == 0:
            logger.info(f"Zero std for channel {channels[i]} ({columns[channels[i]]}). Setting std to 1.")
            logger.info(f"Mean: {data_means[i]}")
            assert(data_means[i] == 0)
            data_stds[i] = 1
        elif std < 0:
            raise ValueError("Negative std value")
    return data_means, data_stds

def remove_zero_std_local(data_means, data_stds, channels, columns, logger, basin_list):
    for i, basin_std in enumerate(data_stds):
        for j, std in enumerate(basin_std):
            if std == 0:
                logger.info(f"Zero std for basin {basin_list[i]} channel {channels[j]} ({columns[channels[j]]}). Setting std to 1.")
                logger.info(f"Mean: {data_means[i][j]}")
                data_stds[i][j] = 1
            elif std < 0:
                raise ValueError("Negative std value")
    return data_means, data_stds

def load_dataset(file, data_dir):
    dataset = np.load(os.path.join(data_dir, "{}.npz".format(file)), allow_pickle=True)
    return dataset

def get_data(dataset, index, unknown, preprocessed=True, index_id=0):
    data = dataset["data"]
    if preprocessed:
        data = (data-dataset["train_data_means"])/dataset["train_data_stds"]
    data = np.nan_to_num(data, nan=unknown)
    if type(dataset[index][0]) != np.float:
        data = data[dataset[index][index_id]]
    else:
        data = data[dataset[index]]
    return data


def SampleData(train_idx, n_steps, shift, num_samples):
    """
    Generates a collection of index arrays that can be used to sample data.

    Args:
    - train_idx (array): An array of indices representing the data.
    - n_steps (int): The sequence length (window size) for each sample.
    - shift (int): The shift length for regular sampling. 
                   - If shift > 0: regular shift sampling.
                   - If shift == 0: random sampling.
    - num_samples (int): The number of random samples to generate when shift == 0.

    Returns:
    - train_idx_arr (array): An array of sampled indices.
    """
    
    total_indices = train_idx.shape[0]
    print(total_indices)
    if n_steps > total_indices:
        raise ValueError("n_steps is larger than the data size")

    # Regular shift sampling
    if shift > 0:
        # List to collect sampled index arrays
        sample_list = []
        
        # Iterate over indices with the given shift
        for i in np.arange(0, total_indices, shift):
            # Stop if the window exceeds the total data
            if i + n_steps > total_indices:
                break
            # Collect the current sample
            sample_list.append(train_idx[i:i + n_steps])
        
        # Ensure the last segment is added if not covered by the loop
        if not np.array_equal(train_idx[-n_steps:], sample_list[-1]):
            sample_list.append(train_idx[-n_steps:])
        
        # Convert the list of samples to a numpy array
        train_idx_arr = np.array(sample_list)

    # Random sampling
    elif shift == 0:
        # Generate start indices for possible windows
        start_indices = np.arange(0, total_indices - n_steps + 1)
        # Randomize the start indices
        np.random.shuffle(start_indices)
        # Limit the number of samples to the smaller of num_samples or available indices
        num_samples = min(num_samples, start_indices.shape[0])
        
        # Create an array to store the samples
        train_idx_arr = np.zeros((num_samples, n_steps), dtype=int)
        
        # Fill the array with randomly sampled windows
        for i in range(num_samples):
            start_idx = start_indices[i]
            train_idx_arr[i, :] = train_idx[start_idx:start_idx + n_steps]

    return train_idx_arr

'''
# preprocessing
'''
def init_one_feat(feature,idx):
    '''
    This function helps to create arrays to contain copied initial values in data for CMB training algorithm
    Input:
        feature: an input data matrix
        idx: the feature index that needs to be converted to an initial values array.
    Return:
        res: the converted input data matrix.
    '''
    res = np.copy(feature)
    dup = res[:,:,0,idx]
    assert(len(dup.shape)<4)
    dup = dup[:,:,np.newaxis,:]
    n_steps = feature.shape[2]
    dup = np.repeat(dup, n_steps, axis=2)
    res[:,:,:,idx] = dup
    return res

'''
# Postprocessing
'''
def get_pred_agg(pred, y, idx_arr, n_steps, keep='last_half'):
    '''
    Aggregate the prediction sequence. On testing.
    pred: basins, #segment, window, output_chanel.
    y: basins, length, output_chanel
    pred_agg: basins, length, output_chanel
    cnt: basins, length, output_chanel
    idx_arr: #segment, window
    '''
    if len(y.shape) == 4:
        assert(y.shape[3] == 1)
        y = y[:,:,:,0]
        
    pred_agg = np.zeros(y.shape)
    if len(pred.shape) == 3:
        pred = pred[:,:,:,np.newaxis]
    assert(len(pred.shape) == 4)
    cnt = np.zeros(y.shape)
    seg_num = pred.shape[1]
    
    # Keep the last half
    if keep == 'last_half':
        for i in range(seg_num):
            if i == 0:
                cidx = idx_arr[i,:]
                pred_agg[:,cidx] = pred[:,i,:,:]

            else:
                cidx = idx_arr[i][int(n_steps/2):]
                pred_agg[:,cidx] = pred_agg[:,cidx] + pred[:,i,int(n_steps/2):,:]

            cnt[:, cidx] = cnt[:, cidx] + 1
    elif keep == 'first_half':
        for i in range(seg_num):
            if i == seg_num-1:
                cidx = idx_arr[i,:]
                pred_agg[:,cidx] = pred[:,i,:,:]
            else:
                cidx = idx_arr[i][:int(n_steps/2)]
                pred_agg[:,cidx] = pred_agg[:,cidx] + pred[:,i,:int(n_steps/2),:]
            cnt[cidx] = cnt[cidx] + 1

    assert(np.all(cnt>0))
    pred_agg = pred_agg*1.0/cnt
    return pred_agg


def get_pred_agg_non_overlap(pred, y, idx_arr, n_steps, stride):
    """
    Aggregate the prediction sequence and only keep the non-overlapping tail of each segment.
    
    Args:
    - pred: (basins, #segment, window, output_channel) - The predictions.
    - y: (basins, length, output_channel) - The ground truth data.
    - idx_arr: (#segment, window) - The index array.
    - n_steps: int - The window size (number of steps).
    - stride: int - The stride size determining the overlap between segments.
    
    Returns:
    - pred_agg: (basins, length, output_channel) - The aggregated predictions.
    """
    
    # If y has 4 dimensions, reduce it to 3D by removing the last dimension if it's singleton
    if len(y.shape) == 4:
        assert y.shape[3] == 1, "The last dimension of y should be singleton."
        y = y[:, :, :, 0]

    # Initialize pred_agg and cnt to accumulate predictions and count contributions
    pred_agg = np.zeros_like(y)
    cnt = np.zeros_like(y)

    # Ensure pred has 4 dimensions (basins, #segment, window, output_channel)
    if len(pred.shape) == 3:
        pred = pred[:, :, :, np.newaxis]  # Add a singleton dimension for output_channel

    assert len(pred.shape) == 4, "Predictions should have 4 dimensions."
    
    seg_num = pred.shape[1]

    # Process each segment and only keep the non-overlapping part
    for i in range(seg_num):
        if i == 0:
            # For the first segment, keep the entire window
            cidx = idx_arr[i, :]
            pred_agg[:, cidx] = pred[:, i, :, :]
            cnt[:, cidx] += 1
        else:
            # For subsequent segments, keep only the non-overlapping part
            overlap_size = n_steps - stride
            cidx = idx_arr[i, overlap_size:]  # Take only the non-overlapping part
            pred_agg[:, cidx] += pred[:, i, overlap_size:, :]
            cnt[:, cidx] += 1
            
    # Ensure that all positions in cnt have been updated
    assert np.all(cnt > 0), "Some indices were not updated in the count matrix."

    # Average the predictions by dividing by the counts
    pred_agg /= cnt

    return pred_agg
