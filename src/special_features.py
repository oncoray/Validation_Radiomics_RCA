import os
import pandas as pd
import numpy as np
from mirp import extract_images, extract_features
import src.image_feature_processing as proc
from skimage.filters.rank import entropy
from scipy.ndimage import uniform_filter
from skimage.morphology import disk, square
from skimage.util import img_as_ubyte
import copy

def compute_entropy_2d(volume, length=3, shape="disk"):
    """
    Compute 2D entropy maps for a 3D volume, slice by slice.

    Parameters
    ----------
    volume : np.ndarray
        3D input volume (z, y, x).
    radius : int, optional
        Radius/half-size of neighborhood.
    shape : str, optional
        Neighborhood shape: "disk" or "square". Default is "disk".

    Returns
    -------
    entropy_vol : np.ndarray
        Entropy volume with same shape as input.
    """
    length  = int(np.round(length))
    entropy_vol = np.zeros_like(volume, dtype=np.float32)

    if shape == "disk":
        radius = length
        selem = disk(radius)
    elif shape == "square":
        if length % 2 == 0:
            selem = square(length + 1)  # square side length must be odd
        else:
            selem = square(length)
    else:
        raise ValueError("shape must be 'disk' or 'square'")

    for z in range(volume.shape[0]):
        slice_ = volume[z]
        norm_slice = img_as_ubyte((slice_ - np.min(slice_)) / (np.ptp(slice_) + 1e-8))
        entropy_vol[z] = entropy(norm_slice, selem)

    return entropy_vol

def compute_skewness_2d(volume, length=3, shape="disk"):
    """
    Compute 2D local skewness maps for a 3D volume (slice-by-slice),
    using fast mean/variance filtering instead of generic_filter.

    Parameters
    ----------
    volume : np.ndarray
        3D input volume (z, y, x).
    length : int, optional
        Radius or half-size of neighborhood.
    shape : str, optional
        "disk" or "square". Default is "disk".

    Returns
    -------
    skewness_vol : np.ndarray
        Skewness volume (same shape as input).
    """
    print('Ich starte die neue Funktion')
    length = int(np.round(length))
    skewness_vol = np.zeros_like(volume, dtype=np.float32)

    # Approximate disk by square if necessary (for speed)
    if shape == "disk":
        size = 2 * length + 1
    elif shape == "square":
        size = length if length % 2 else length + 1
    else:
        raise ValueError("shape must be 'disk' or 'square'")

    for z in range(volume.shape[0]):
        img = volume[z].astype(np.float32)
        # Fast mean and variance via uniform filter
        mean = uniform_filter(img, size=size, mode='reflect')
        mean2 = uniform_filter(img**2, size=size, mode='reflect')
        mean3 = uniform_filter(img**3, size=size, mode='reflect')

        var = mean2 - mean**2
        std = np.sqrt(np.maximum(var, 1e-8))

        skew = (mean3 - 3*mean*var - mean**3) / (std**3 + 1e-8)
        skewness_vol[z] = np.clip(skew, -10, 10)  # limit extreme values

    return skewness_vol


def calculate_fractal_dim(image_bin,mask):
    # first binarized image 0-50
    image_borders = proc.extract_borders(image_bin,diagonal=False)
    cropped_image, cropped_mask = proc.crop_mask(image_borders,mask)
    cropped_image[cropped_mask == False] = 0

    fds = []
    for i in range(cropped_image.shape[0]):
        
        img = cropped_image[i,:,:]
        if np.any(img):
            fd = proc.fractal_dimension(img, min_box_size=2, max_box_size=None, plot=False)
        else:
            fd = 0.0
        fds.append(fd)
    return fds  

 

def Coppola_2021(path,img_path):

    tp = 'pre'
    mod = 'T2w'

    data = extract_images(
    image= img_path,
    image_sub_folder = os.path.join(tp,mod,'img'),
    mask_sub_folder = os.path.join(tp,mod,'mask'),
    roi_name= ['tumour','tumour_1', 'tumour2','tumour 2','tumour_2', 'tumour (2)'],
    mask_merge = True,
    image_export_format="native",
    parallel_backend = 'joblib',
    num_cpus=os.cpu_count(),
    )
    print('Start calculating entropy maps')
    img = []
    mask = []
    status = 10

    for i in range(len(data)):
        img.append(data[i][0])
        mask.append(data[i][1])

    for j in range(len(img)):
        volume = img[j][0].get_voxel_grid()
        spacing = img[j][0].image_spacing[1]
        length = 5/spacing
        entropy_vol = compute_skewness_2d(volume, length=length, shape="square")
        img[j][0].set_voxel_grid(entropy_vol)

        if j/len(img) >= status/100:
            print(status,'% are done!')
            status = status + 10

    feature_data = extract_features(
    image=img,
    mask=mask,
    by_slice=True,
    base_feature_families = 'ih',
    base_discretisation_method = 'fixed_bin_number',
    base_discretisation_n_bins = 32,
    
    parallel_backend = 'joblib',
    num_cpus=os.cpu_count(),
    )

    features = pd.concat(feature_data, ignore_index=True)

    sites = ['RCA-','MTU-','F-','FR-']

    for i,filename in enumerate(features.image_directory):

        for sub in sites:
            pos = filename.find(sub)
            if pos != -1:
                start = pos
                end = filename.find('\\',start)
        features.loc[i,'image_file_name'] = filename[start:end]

    features = features.rename(columns={'image_file_name':'SSID'})
    new_features = features[['SSID','ih_entropy_fbn_n32']]
    new_features = new_features.rename(columns =  {'ih_entropy_fbn_n32':'skewness_of_entropy'})


    save_name = os.path.join(path,'4_feature_data','feature_data_pre_T2w.csv')
    all_features = pd.read_csv(save_name,sep =';')

    all_features[new_features.columns[1:]] = 0.0

    all_features.set_index('SSID', inplace=True)
    all_features.update(new_features.set_index('SSID'))
    all_features.reset_index(inplace=True)
    all_features.to_csv(save_name,sep = ';', index=False)

def Ferrari_2019(path,img_path):

    tp = 'pre'
    mod = 'T2w'

    data = extract_images(
    image= img_path,
    image_sub_folder = os.path.join(tp,mod,'img'),
    mask_sub_folder = os.path.join(tp,mod,'mask'),
    roi_name= ['tumour','tumour_1', 'tumour2','tumour 2','tumour_2', 'tumour (2)'],
    mask_merge = True,
    image_export_format="native",
    parallel_backend = 'joblib',
    num_cpus=os.cpu_count(),
    )
    print('Start calculating entropy maps')
    img = []
    mask = []
    status = 10

    for i in range(len(data)):
        img.append(data[i][0])
        mask.append(data[i][1])

    for j in range(len(img)):
        volume = img[j][0].get_voxel_grid()
        spacing = img[j][0].image_spacing[1]
        #length = 5/spacing
        entropy_vol = compute_entropy_2d(volume, length=3, shape="disk")
        img[j][0].set_voxel_grid(entropy_vol)

        if j/len(img) >= status/100:
            print(status,'% are done!')
            status = status + 10

    feature_data = extract_features(
    image=img,
    mask=mask,
    by_slice=True,
    base_feature_families = 'stat',
    parallel_backend = 'joblib',
    num_cpus=os.cpu_count(),
    )

    features = pd.concat(feature_data, ignore_index=True)

    sites = ['RCA-','MTU-','F-','FR-']

    for i,filename in enumerate(features.image_directory):

        for sub in sites:
            pos = filename.find(sub)
            if pos != -1:
                start = pos
                end = filename.find('\\',start)
        features.loc[i,'image_file_name'] = filename[start:end]

    features = features.rename(columns={'image_file_name':'SSID'})
    new_features = features[['SSID','stat_mean','stat_var','stat_max']]
    new_features['stat_var'] = np.sqrt(new_features['stat_var'])
    new_features = new_features.rename(columns =  {'stat_mean':'mean_of_entropy',
                                                   'stat_var':'std_of_entropy',
                                                   'stat_max':'max_of_entropy'})


    save_name = os.path.join(path,'4_feature_data','feature_data_pre_T2w.csv')
    all_features = pd.read_csv(save_name,sep =';')

    all_features[new_features.columns[1:]] = 0.0
    all_features['stat_std'] = np.sqrt(all_features['stat_var'])
    all_features.set_index('SSID', inplace=True)
    all_features.update(new_features.set_index('SSID'))
    all_features.reset_index(inplace=True)
    all_features.to_csv(save_name,sep = ';', index=False)


def Petkovska_2020(path,img_path):
    save_name = os.path.join(path,'4_feature_data','feature_data_pre_T2w.csv')
    all_features = pd.read_csv(save_name,sep =';')    
    all_features['gabor_s_2.0_g_1.5_l_1.4_t_30.0_3D_stat_std'] = np.sqrt(all_features['gabor_s_2.0_g_1.5_l_1.4_t_30.0_3D_stat_var'])
    #all_features['gabor_s_2.0_g_1.0_l_4.0_t_93.6_3D_stat_std'] = np.sqrt(all_features['gabor_s_2.0_g_1.0_l_4.0_t_93.6_3D_stat_var'])
    all_features.to_csv(save_name,sep = ';', index=False)

def Cusumano_2017(path,image_path):
    tp = 'pre'
    mod = 'T2w'

    image_path = os.environ["VALIDATION_IMAGE_DIR"]

    data = extract_images(
    image= image_path,
    image_sub_folder = os.path.join(tp,mod,'img'),
    mask_sub_folder = os.path.join(tp,mod,'mask'),
    roi_name= ['tumour','tumour_1', 'tumour2','tumour 2','tumour_2', 'tumour (2)'],
    mask_merge = True,
    image_export_format="native",
    parallel_backend = 'joblib',
    num_cpus=os.cpu_count(),   

    by_slice=True,
    new_spacing = 0.7)

    print('Start calculating fractal dimension')
    img = []
    mask = []

    for i in range(len(data)):
        img.append(data[i][0])
        mask.append(data[i][1])

    new_features = pd.DataFrame(columns = ['SSID','FD_40_100_max'])
    sites = ['RCA-','MTU-','F-','FR-']


    for j in range(len(img)):
        filename = img[j][0].object_metadata['dir_path'] 
        for sub in sites:
            pos = filename.find(sub)
            if pos != -1:
                start = pos
                end = filename.find('\\',start)
        new_features.loc[j,'SSID'] = filename[start:end]


        volume = img[j][0].get_voxel_grid()
        cur_mask = mask[j][0].roi.get_voxel_grid()
        
        
        image_norm = proc.normalize_in_mask(volume,cur_mask,1,99)
        image_bin = proc.binarize(image_norm,0.4,1)
        fds = calculate_fractal_dim(image_bin,cur_mask)  
        new_features.loc[j,'FD_40_100_max'] = np.max(fds)

    save_name = os.path.join(path,'4_feature_data','feature_data_pre_T2w.csv')
    all_features = pd.read_csv(save_name,sep =';')

    all_features['FD_40_100_max'] = 0.0
    all_features['FD_40_100_max'] = all_features['FD_40_100_max'].astype('float64')

    all_features.set_index('SSID', inplace=True)
    all_features.update(new_features.set_index('SSID'))
    all_features.reset_index(inplace=True)
    all_features.to_csv(save_name,sep = ';', index=False)


def Cusumano_2020(path,image_path):
    tp = 'pre'
    mod = 'T2w'

    data = extract_images(
    image= image_path,
    image_sub_folder = os.path.join(tp,mod,'img'),
    mask_sub_folder = os.path.join(tp,mod,'mask'),
    roi_name= ['tumour','tumour_1', 'tumour2','tumour 2','tumour_2', 'tumour (2)'],
    mask_merge = True,
    image_export_format="native",
    parallel_backend = 'joblib',
    num_cpus=os.cpu_count(),   

    by_slice=True,
    new_spacing = 0.7)

    print('Start calculating entropy maps')
    img = []
    mask = []

    for i in range(len(data)):
        img.append(data[i][0])
        mask.append(data[i][1])   

    new_features = pd.DataFrame(columns=['SSID',
                                    'FD_max_0_50','FD_med_0_50','RLM_glnu_0_50',
                                    'FD_max_40_80',
                                    'asphericity_10_20',
                                    'variance_10_30','compactness_10_30'])

    sites = ['RCA-','MTU-','F-','FR-']

    # create containers for the altered images to use them later in mirp
    img_0_50 = copy.deepcopy(img)
    img_10_20 = copy.deepcopy(img)
    img_10_30 = copy.deepcopy(img)

    mask_10_20 = copy.deepcopy(mask)
    mask_10_30 = copy.deepcopy(mask)

    for j in range(len(img)):
        filename = img[j][0].object_metadata['dir_path'] 
        for sub in sites:
            pos = filename.find(sub)
            if pos != -1:
                start = pos
                end = filename.find('\\',start)
        new_features.loc[j,'SSID'] = filename[start:end]

        # get volume and mask
        volume = img[j][0].get_voxel_grid()
        cur_mask = mask[j][0].roi.get_voxel_grid()
        
        # normalize image
        image_norm = proc.normalize_in_mask(volume,cur_mask,1,99)    
        # 0_50
        image_bin_0_50 = proc.binarize(image_norm,0,0.5)
        fds_0_50 = calculate_fractal_dim(image_bin_0_50,cur_mask)  
        new_features.loc[j,'FD_max_0_50'] = np.max(fds_0_50)
        new_features.loc[j,'FD_med_0_50'] = np.median(fds_0_50)
        # overwrite image with binary image in container
        img_0_50[j][0].set_voxel_grid(image_bin_0_50)

        # 40_80
        image_bin_40_80 = proc.binarize(image_norm,0.4,0.8)
        fds_40_80 = calculate_fractal_dim(image_bin_40_80,cur_mask)  
        new_features.loc[j,'FD_max_40_80'] = np.max(fds_40_80)

        # 10_20
        image_bin_10_20 = proc.binarize(image_norm,0.1,0.2)
        mask_bin_10_20 = cur_mask * image_bin_10_20
        img_10_20[j][0].set_voxel_grid(image_bin_10_20)
        mask_10_20[j][0].roi.set_voxel_grid(mask_bin_10_20)

        # 10_30
        image_bin_10_30 = proc.binarize(image_norm,0.1,0.3)
        mask_bin_10_30 = cur_mask * image_bin_10_30
        img_10_30[j][0].set_voxel_grid(image_bin_10_30)
        mask_10_30[j][0].roi.set_voxel_grid(mask_bin_10_30)

    data_0_50 = extract_features(
    image = img_0_50,
    mask =mask,
    parallel_backend = 'joblib',
    num_cpus=os.cpu_count(),
    by_slice = True,
    base_feature_families = ['glrlm'],
    base_discretisation_method = "fixed_bin_number",
    base_discretisation_n_bins = 2,
    no_approximation=False)

    features_0_50 = pd.concat(data_0_50)
    new_features['RLM_glnu_0_50'] = features_0_50['rlm_glnu_2d_s_mrg_fbn_n2'].reset_index(drop=True)

    data_10_20 = extract_features(
    image = img_10_20,
    mask =mask_10_20,
    parallel_backend = 'joblib',
    num_cpus=os.cpu_count(),
    by_slice = True,
    base_feature_families = ['morph'],
    no_approximation=False
    )

    features_10_20 = pd.concat(data_10_20)
    new_features['asphericity_10_20'] = features_10_20['morph_asphericity'].reset_index(drop=True)


    data_10_30_morph = extract_features(
    image = img_10_30,
    mask =mask_10_30,
    parallel_backend = 'joblib',
    num_cpus=os.cpu_count(),
    by_slice = True,
    base_feature_families = ['morph'],

    no_approximation=False
    )

    features_10_30_morph = pd.concat(data_10_30_morph)
    new_features['compactness_10_30'] = features_10_30_morph['morph_comp_1'].reset_index(drop=True)


    data_10_30 = extract_features(
    image = img_10_30,
    mask =mask,
    parallel_backend = 'joblib',
    num_cpus=os.cpu_count(),
    by_slice = True,
    base_feature_families = ['stat']

    #no_approximation=True
    )

    features_10_30 = pd.concat(data_10_30)
    new_features['variance_10_30'] = features_10_30['stat_var'].reset_index(drop=True)


    save_name = os.path.join(path,'4_feature_data','feature_data_pre_T2w.csv')
    all_features = pd.read_csv(save_name,sep =';')

    all_features[new_features.columns[1:]] = 0.0

    all_features.set_index('SSID', inplace=True)
    all_features.update(new_features.set_index('SSID'))
    all_features.reset_index(inplace=True)
    all_features.to_csv(save_name,sep = ';', index=False)
