# -*- coding: utf-8 -*-
import os
import numpy as np
import matplotlib.pyplot as plt 
import urllib.request 
import gdown
from sklearn.model_selection import train_test_split

# Relative import for your project structure
from . import load_data_utils as utils

def namestr(obj, namespace):
    return [name for name in namespace if namespace[name] is obj]

def get_shapes(np_arr_list):
    """Returns text, each line is shape and dtype for numpy array in list"""
    shapes = ""
    for i in np_arr_list:
        my_name = namestr(i, globals())
        shapes += (my_name[0] + " shape is " + str(i.shape) \
            + " data type is " + str(i.dtype) + "\n")
    return shapes

def get_py_file(fname, url):
    """checks for local file, if none downloads from URL."""
    if (os.path.exists(fname)):
        print ("Local", fname, "found, skipping download")
    else:
        print("Downloading", fname, "from IMICS git repo")
        urllib.request.urlretrieve(url, filename=fname)

# FIXED: Updated URL to point to 'utils' subfolder to avoid 404 error
get_py_file(fname='load_data_utils.py', 
            url='https://raw.githubusercontent.com/imics-lab/load_data_time_series/main/utils/load_data_utils.py')


def get_dataset(dataset):
    # Initialize variables to None for safety
    x_train, y_train, x_valid, y_valid, x_test, y_test = None, None, None, None, None, None
    k_size, EPOCHS, t_names = 0, 0, []

    print(f"Attempting to load dataset: '{dataset}'")

    if (dataset == 'MobiAct HAR') or (dataset == 'MobiAct'): # Added 'MobiAct' alias for safety
        target_file = 'MobiAct_Dataset_v1.0.zip'
        if os.path.exists(target_file):
            print("Local MobiAct zip found, skipping download")
        else:
            print("Downloading MobiAct dataset...")
            file_id = "1kt9wtIt7N7SIFQAbav7zcZ_PqTa5HegA"
            url = f'https://drive.google.com/uc?id={file_id}'
            gdown.download(url, output=target_file, quiet=False)
            
        get_py_file(fname = 'mobiact_adl_load_dataset.py',
                url = 'https://raw.githubusercontent.com/imics-lab/load_data_time_series/main/HAR/MobiAct/mobiact_adl_load_dataset.py')
        from mobiact_adl_load_dataset import mobiact_adl_load_dataset
        x_train, y_train, x_valid, y_valid, x_test, y_test = mobiact_adl_load_dataset(incl_val_group = True)
        k_size = 50
        EPOCHS = 50
        t_names = ['JOG','JUM','STD','STN','STU','WAL']

    elif (dataset == 'UniMiB SHAR'):
        get_py_file(fname = 'unimib_adl_load_dataset.py',
                url = 'https://raw.githubusercontent.com/imics-lab/load_data_time_series/main/HAR/UniMiB_SHAR/unimib_shar_adl_load_dataset.py')
        from unimib_adl_load_dataset import unimib_load_dataset
        x_train, y_train, x_valid, y_valid, x_test, y_test = unimib_load_dataset(incl_val_group = True)
        t_names = ['StandingUpFS','StandingUpFL','Walking','Running','GoingUpS','Jumping','GoingDownS','LyingDownFS','SittingDown']
        k_size = 50
        EPOCHS = 60

    elif (dataset == 'UCI HAR'):
        get_py_file(fname = 'uci_har_load_dataset.py',
                    url = 'https://raw.githubusercontent.com/imics-lab/load_data_time_series/main/HAR/UCI_HAR/uci_har_load_dataset.py')
        from uci_har_load_dataset import uci_har_load_dataset
        x_train, y_train, x_valid, y_valid, x_test, y_test = uci_har_load_dataset(incl_val_group = True, incl_xyz_accel= True)
        t_names = ['WALKING','WALKING_UPSTAIRS','WALKING_DOWNSTAIRS','SITTING','STANDING','LAYING']
        k_size = 50
        EPOCHS = 120

    elif (dataset == 'TWristAR'):
        get_py_file(fname = 'twristar_load_dataset.py',
                    url = 'https://raw.githubusercontent.com/imics-lab/load_data_time_series/main/HAR/TWristAR/twristar_load_dataset.py')
        import twristar_load_dataset as twristar_load_dataset 
        x_train, y_train, x_valid, y_valid, x_test, y_test \
                                = twristar_load_dataset.twristar_load_dataset(
                                    incl_val_group = True,
                                    one_hot_encode = True)
        t_names = list(twristar_load_dataset.label_map_twristar.get('label').keys())
        t_names.remove('Undefined')
        k_size = 16
        EPOCHS = 100

    elif (dataset == 'Leotta_2021'):
        get_py_file(fname = 'leotta_2021_load_dataset.py',
                    url = 'https://raw.githubusercontent.com/imics-lab/load_data_time_series/main/ADL/Leotta_2021/leotta_2021_load_dataset.py')
        import leotta_2021_load_dataset as leotta_2021_load_dataset
        x_train, y_train, x_valid, y_valid, x_test, y_test = leotta_2021_load_dataset.leotta_2021_load_dataset(incl_val_group = True, one_hot_encode = True)
        t_names = list(leotta_2021_load_dataset.label_map_leotta.get('label').keys())
        k_size = 100
        EPOCHS = 50

    elif (dataset == 'SHL'):
        target_zip = 'SHL_20hz_for_gentry.zip'
        if not os.path.exists(target_zip):
            print(f"Downloading {target_zip}...")
            file_id = "1ApHVQ-P2reO6ctNVxeHHxCHeoNlp6c9P"
            gdown.download(id=file_id, output=target_zip, quiet=False)
        else:
            print(f"Local {target_zip} found, skipping download")

        utils.unzip_into_dir(target_zip, 'SHL')
        input_dir = './SHL'
        x_train = np.load(input_dir + '/'+'x_train.npy')
        x_train = np.delete(x_train, [0,1,2], 2) 
        x_test = np.load(input_dir + '/'+'x_test.npy')
        x_test = np.delete(x_test, [0,1,2], 2) 
        y_train = np.load(input_dir + '/'+'y_train.npy')
        y_test = np.load(input_dir + '/'+'y_test.npy')
        
        x_train, x_valid, y_train, y_valid = train_test_split(x_train, y_train, test_size=0.10, random_state=42, stratify=y_train)
        t_names = ['Still', 'Walking', 'Run', 'Bike', 'Car', 'Bus', 'Train', 'Subway']
        k_size = 15
        EPOCHS = 100

    elif (dataset == 'Gesture Phase Segmentation'):
        get_py_file(fname = 'gesture_phase_segmentation_load_dataset.py',
                    url = 'https://raw.githubusercontent.com/imics-lab/load_data_time_series/main/Gesturing_Signing/gesture_phase_segmentation_load_dataset.py')
        from gesture_phase_segmentation_load_dataset import gesture_phase_segmentation_load_dataset
        x_train, y_train, x_valid, y_valid, x_test, y_test, log_info \
                                = gesture_phase_segmentation_load_dataset(
                                    incl_val_group = True,
                                    return_info_dict = True)
        x_test = x_valid.copy()
        y_test = y_valid.copy()
        t_names = ["Rest", "Preparation", "Stroke","Hold", "Retraction"]
        k_size = 9
        EPOCHS = 100

    else:
        # FIXED: Raise error instead of printing and crashing later
        raise ValueError(f"Dataset '{dataset}' is not recognized. Please check config.yaml. Options are: MobiAct HAR, UniMiB SHAR, UCI HAR, TWristAR, Leotta_2021, SHL")

    # If we get here, variables are guaranteed to exist
    print(utils.tabulate_numpy_arrays({'x_train':x_train,'y_train':y_train,
                                    'x_valid':x_valid,'y_valid':y_valid,
                                    'x_test':x_test,'y_test':y_test}))
    
    return x_train, y_train, x_valid, y_valid, x_test, y_test, k_size, EPOCHS, t_names