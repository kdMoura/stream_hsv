"""
Model learning and testing. 

@author: de Moura, K.
"""
import argparse
import json
import math
import os 
import pickle
from tqdm import tqdm
from typing import Any, List, Tuple, Union
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC

from shsv.data import get_stream_data, load_diss_data
from shsv.util import Dummy, check_query_strategy_params, load_class

warnings.filterwarnings("ignore", category=ConvergenceWarning, module='sklearn.linear_model')

MODEL_CHOICES = ['sgd', 'svm']

def batch_training(args):
    print("--- BATCH TRAINING ---")
    print(args)

    file_n = '' if args.file_number is None else args.file_number

    output_path = args.f_output_path   
    
    model_choice = args.model
    
    seed = args.seed
    
    
    if model_choice not in MODEL_CHOICES:
        raise ValueError(f"Invalid model choice. Expected one of: {MODEL_CHOICES}, but got: {model_choice}")
   
    train_data_folder = args.f_train_path
    files = os.listdir(train_data_folder)
    
    # Separate filenames into "tr" and "ts" lists
    tr_files =  [files for files in files if "_tr" in files]
    

    tr_files.sort(key=lambda x: int(x.split("__n")[1].split("_")[0]))
    print(f'Available training files: {tr_files}')
    
    # Create result folder
    if not os.path.exists(output_path):
        print(f"Creating folder: {output_path}")
        os.makedirs(output_path)
    
    for tr_f in tr_files:

        if not 'n'+str(file_n) in tr_f:
            continue
        print(f"Processing: {tr_f}")
        
       
        
        tr_x, tr_y, *_ = load_diss_data(os.path.join(train_data_folder, tr_f))
        
        if model_choice == 'sgd':
            
             model = SGDClassifier(loss='hinge', 
                                   random_state=seed,
                                   alpha=0.1,
                                   eta0=1,
                                   max_iter=2000,
                                   tol=0.001)
               
        else: #model_choice == 'svm':
            model = SVC(C=1, gamma=2**-11) 
       
        
        model.fit(tr_x, tr_y)

        # Save model
        o_filename = f"model_{model_choice}_"+tr_f.replace(".npz",".pkl")
        with open(os.path.join(output_path, o_filename), 'wb') as f:
            pickle.dump(model, f)

def batch_test(args):
    
    print("--- BATCH TEST ---")
    print(args)
    print('---------------')
    
    models_path = args.f_model_path
    
    test_set_path =  args.f_test_path 
    
    output_path =  args.f_output_path
    
    m_files_list  = os.listdir(models_path) 
    ts_files_list = os.listdir(test_set_path)
  
    m_files =  [file for file in m_files_list if ".pkl" in file]
    ts_files = [files for files in ts_files_list if "_ts" in files]
    
    
    m_files.sort(key=lambda x: int(x.split("__n")[1].split("_")[0]))
    ts_files.sort(key=lambda x: int(x.split("__n")[1].split("_")[0]))
    
    batch = 1000
    
    for m, ts in zip(m_files, ts_files[0:len(m_files)]):
        print(f'model: {m}')
        print(f'test:{ts} ')
        
        model = None 
        test_x, test_y, test_ds = None, None, None
        
        with open(os.path.join(models_path, m), 'rb') as f:
            model = pickle.load(f)
    
        test_x, test_y, *test_ds = load_diss_data(os.path.join(test_set_path, ts))
            
        o_pred = []
        o_proba_class0 = []
        o_proba_class1 = []
        o_label = []
               
        for bi in range(0,test_x.shape[0], batch):
            ts_x = test_x[bi:bi+batch]
            ts_y = test_y[bi:bi+batch]
            
            pred = model.predict(ts_x)
            o_pred.extend(pred)
            o_proba_class0.extend(np.zeros_like(pred))
            decisionf = model.decision_function(ts_x) 
            o_proba_class1.extend(decisionf)
            o_label.extend(ts_y)

        #Create result folder
        if not os.path.exists(output_path):
            print(f"Creating folder: {output_path}")
            os.makedirs(output_path)
            
        o_filename = "pred#"+m.replace(".pkl","#")+ts.replace(".npz",".csv")
        
        pd.DataFrame({'pred': o_pred, 
                      'proba_class0': o_proba_class0 , 
                      'proba_class1': o_proba_class1,
                      'label': o_label,
                      'ref_idxs': test_ds[0],
                      'q_idxs': test_ds[1],
                      'ref_users': test_ds[2],
                      'q_users': test_ds[3],
                      'q_type': test_ds[4]
                      }
                     ).to_csv(os.path.join(output_path, o_filename), sep='\t')

        print(f'Saving predictions in: {o_filename}') 
        print('---------------')
      
    
def _test_chunk( model: Union[SGDClassifier, SVC], test_x: np.ndarray) -> Tuple[List[int], List[float]]:
    """
    Tests a model on a chunk from the stream, returning the predictions and decision function scores.

    Parameters:
    -----------
        model (BaseEstimator): 
            The trained machine learning model with `predict` and `decision_function` methods.
        test_x (np.ndarray): 
            The input features for the test data, with shape (n_samples, n_features).

    Returns:
    --------
        Tuple[List[int], List[float]]: A tuple containing two lists:
            - `y_preds`: The predicted class labels for the test data.
            - `y_dfunctions`: The decision function scores for the test data.
    """
    batch = 1000
    y_preds = []
    y_dfunctions = []
    
    for bi in range(0,test_x.shape[0], batch):

        ts_x = test_x[bi:bi+batch]
        
        y_pred  = model.predict(ts_x)
   
        y_dfunction = model.decision_function(ts_x)
        
        y_preds.extend(y_pred)
        y_dfunctions.extend(y_dfunction)
        
    return y_preds, y_dfunctions

def _train_chunk(
    rng: np.random.RandomState,
    model: Union[SGDClassifier, SVC],
    model_choice: str,
    x_values: np.ndarray,
    y_values: np.ndarray,
    tr_classes: np.ndarray,
    sig_ids: np.ndarray,
    chunk_size: int,
    labeling_budget: float,
    query_strategy: Any,
) -> Union[SGDClassifier, SVC]:
    """
    Train a chunk using active learning with a labeling budget.

    Parameters:
    -----------
        rng: np.random.RandomState
            Random number generator for reproducibility.
        model: Union[SGDClassifier, SVC]
            The machine learning model used for training.
        model_choice: str
            The type of model ('sgd' or 'svm').
        x_values: np.ndarray
            The input features for training.
        y_values: np.ndarray
            The target labels for training.
        tr_classes: np.ndarray
            Unique classes for training.
        sig_ids: np.ndarray
            The id of the claimed signature of each sample in x_values.
        chunk_size: int
            The number of signatures (genuine and random forgeries) in the chunk.
        labeling_budget: float
            The proportion of signatures to query for labeling (0 < labeling_budget <= 1).
        query_strategy: Any
            Instance of a query strategy (see shsv.util). If Dummy, the model is not updated.

    Returns:
    --------
        Union[SGDClassifier, SVC]: The updated model.
    """
    if model_choice != 'sgd' or isinstance(query_strategy, Dummy):
        return model
    
    if len(x_values) == 1:
        x_values = x_values[0].reshape(1, -1)
        y_values = np.atleast_1d(y_values[0])
    
    # Determine the number of signatures to query
    n_queries = math.ceil(chunk_size * labeling_budget)
    
    if labeling_budget != 1.0 and n_queries < chunk_size:
        # Query signatures to label
        queried_indices = query_strategy.query(x_values, model, sig_ids, batch_size=n_queries)
    
        # Oracle labeling for queried signatures
        y_values = y_values[queried_indices]
        x_values = x_values[queried_indices]

    # Train the model
    model.partial_fit(x_values, y_values, classes=tr_classes)
    
    indices = np.arange(len(x_values))
    partial_itr = 100 # Repeat 100 times for better results. By default, partial_fit does one iteration
    for _ in range(partial_itr - 1):
        rng.shuffle(indices)
        model.partial_fit(x_values[indices], y_values[indices], classes=tr_classes)

    return model

def _store_predictions( existing_df: pd.DataFrame, 
                        chunk: Union[int, slice], 
                        tr_y: np.ndarray, 
                        y_pred: List[int], 
                        decision: List[float], 
                        ds: List[np.ndarray], 
                        n_ref: int, 
                        test_filename_list: List[str]) -> pd.DataFrame:
    """
    Stores predictions, decision functions, and associated metadata into a DataFrame.

    Parameters:
    -----------
    existing_df : DataFrame
        The existing DataFrame to append the new predictions to.
    chunk : Union[int, slice]
        The index or slice of the chunk being processed.
    tr_y : ndarray
        The ground truth labels for the chunk.
    y_pred : List[int]
        The predicted labels for the chunk.
    decision : List[float]
        The decision function values for the chunk.
    ds : List[ndarray]
        A list of ndarrays containing the metadata:
        - ds[0]: ref_idxs
        - ds[1]: q_idxs
        - ds[2]: ref_users
        - ds[3]: q_users
        - ds[4]: q_type
    n_ref : int
        The number of reference signatures.
    test_filename_list : List[str]
        The list of test filenames corresponding to the chunk.

    Returns:
    --------
    DataFrame
        A DataFrame containing the predictions, decision functions, and metadata, appended to the existing DataFrame.
    """
    
    new_df = pd.DataFrame({
        "pred": y_pred,
        "proba_class0": len(y_pred)*[0],
        "proba_class1": decision,
        "label": tr_y[chunk],
        "ref_idxs":  ds[0][chunk], # 'ref_idxs':
        "q_idxs":  ds[1][chunk], # 'q_idxs': 
        "ref_users": ds[2][chunk], #'ref_users'
        "q_users":   ds[3][chunk], #'q_users'
        "q_type": ds[4][chunk], #'q_type'
        "stream_name": test_filename_list,
        "n_ref":   len(y_pred)*[n_ref]
    })
    if existing_df.empty:
        return new_df
  
    return pd.concat([existing_df, new_df], ignore_index=True)
    
def prequential(args):
    print("--- PREQUENTIAL (TEST-THEN-TRAIN) ---")
    print(args)
    print('---------------')

    rng = np.random.RandomState(args.seed)

    n_ref = args.n_ref
    f_number = args.file_number
    output_pred_path = args.f_output_path
    f_test_path = args.f_test_path
    stream_order = args.stream_order
    chunk_size = args.chunk_size # Total number of signatures used for training (only G and RF)
    labeling_budget = args.labeling_budget
    query_strategy_class = load_class(args.query_strategy)    
    query_strategy_params = check_query_strategy_params(args.query_strategy_params)

    query_strategy = query_strategy_class(**query_strategy_params)
    
    ch_size_with_sk = chunk_size + (chunk_size // 2) # Add skilled forgeries for testing. It considers the stream is a sequence of G, RF, SK, G, RF, SK, and so forth.
    diss_chunk = ch_size_with_sk * n_ref

    # Load model
    files = os.listdir(args.f_model_path)
    file_path = [f for f in files if f.endswith('.pkl') and f.count(f"_tr__n{f_number}_")][0]

    if len(file_path) == 0:
        raise ValueError(f"No model found with file number {f_number} in {args.f_model_path}!")
    model_path = os.path.join(args.f_model_path, file_path)
    model = None
    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    model_choice = 'svm' if type(model).__name__ == 'SVC' else 'sgd'
    print(f'Model loaded: name: {model_choice}, file: {file_path}')

    # Create prediction output file
    df_predictions = pd.DataFrame(columns=["pred", "proba_class0", "proba_class1", "label", "ref_idxs", "q_idxs", 
                           "ref_users", "q_users", "q_type", "stream_name", "n_ref"])

    if not os.path.exists(output_pred_path):
        print(f"Creating predictions output folder: {output_pred_path}")
        os.makedirs(output_pred_path)

    model_name = os.path.basename(model_path).replace(".pkl", "")

    csv_name = f'pred#prequential_r{n_ref}_ch{args.chunk_size}_lb{labeling_budget}#{model_name}.csv'
    csv_file_path = os.path.join(output_pred_path, csv_name)

    if os.path.exists(csv_file_path):
        os.remove(csv_file_path)
        print(f"Prediction file '{csv_file_path}' existed and has been deleted.")

    # Load stream
    print('Loading stream...')
    (tr_x, tr_y, *tr_ds), data_sources, stream_index = get_stream_data(rng, f_test_path, f_number, n_ref, stream_order)

    # Create a single id for each claimed signature image
    _, q_idxs, ref_users, q_users, _ = tr_ds
    _, tr_sig_ids = np.unique(np.column_stack((q_users, ref_users, q_idxs, data_sources)),
                              axis=0, 
                              return_inverse=True)
    
    stream_data_sources = np.unique(data_sources).tolist()
    print(f'Stream data source(s): {stream_data_sources}')

    # Create prediction information file (json)
    print('Creating information json file..')
    config_file_data = {'eval_type': 'prequential', 
                        'n_ref': n_ref, 
                        'model': model_name.replace("model_", "").split("_")[0],
                        'model_info': model_name.replace("model_", ""),
                        'model_settings': repr(model),
                        'data_sources': ','.join(stream_data_sources),
                        'arg_chunk_size': args.chunk_size,
                        'chunk_size': ch_size_with_sk,
                        'diss_chunk': diss_chunk,
                        'stream_order': stream_order,
                        'labeling_budget': labeling_budget,
                        'query_strategy_class': args.query_strategy,
                        'query_strategy_params': args.query_strategy_params
                        }

    json_file_path = csv_file_path.replace(".csv", ".json")
    with open(json_file_path, 'w') as json_file:
        json.dump(config_file_data, json_file)

    tr_classes = np.unique(tr_y)

    print('Starting prequential evaluation..')
    
    for samples_counter in tqdm(range(0, len(stream_index), diss_chunk), desc="Processing", file=sys.stdout):
        chunk = stream_index[samples_counter:samples_counter + diss_chunk]
       
        x_values = tr_x[chunk] 
        y_values = tr_y[chunk] 
        test_filename_list = data_sources[chunk]
        
        # Test
        y_pred, y_dfunction = _test_chunk(model, x_values)
        
        # Store results
        df_predictions = _store_predictions(df_predictions, chunk, tr_y, y_pred, y_dfunction, tr_ds, n_ref, test_filename_list )
        
        # Remove skilled forgeries
        ch_without_sk = np.where(tr_ds[-1][chunk] != 3)[0]
        x_values = tr_x[chunk][ch_without_sk] 
        y_values = tr_y[chunk][ch_without_sk]
        sig_ids  = tr_sig_ids[chunk][ch_without_sk]
        
        # Update model
        model = _train_chunk(rng, 
                             model, 
                             model_choice, 
                             x_values, 
                             y_values, 
                             tr_classes, 
                             sig_ids,
                             chunk_size,
                             labeling_budget,
                             query_strategy)
    
    # Save predictions  
    df_predictions.to_csv(csv_file_path, sep='\t', index=False)

if __name__ == '__main__': 
    
    main_parser = argparse.ArgumentParser(description='Model learning and testing.')
    
    subparsers = main_parser.add_subparsers(dest='type', required=True)
    
    # Batch training parameters
    batch_train_args = subparsers.add_parser('batch_train', help='Train models in batch mode')
    batch_train_args.add_argument('--file-number',  type=int, help='Number of the training file to process. If not given, all files in the folder are processed.')
    batch_train_args.add_argument('--f-train-path',  type=str, required=True, help='Path to the folder containing the .npz dissimilarity training files')
    batch_train_args.add_argument('--model',  type=str, choices=MODEL_CHOICES, required=True, help='sgd: Stochastic Gradient Descent, svm: Support Vector Machine')
    batch_train_args.add_argument('--f-output-path',  type=str,  required=True, help='Path to the folder where the trained models (.pkl) will be saved')
    batch_train_args.add_argument('--seed',  type=int,  default=42, help='Seed for reproducibility. Default is 42.')
    batch_train_args.set_defaults(func=batch_training)
    
    # Batch test parameters
    batch_test_args = subparsers.add_parser('batch_test', help='Test models in batch mode')
    batch_test_args.add_argument('--f-test-path',  type=str, required=True, help='Path to the folder containing the .npz dissimilarity test files')
    batch_test_args.add_argument('--f-model-path',  type=str, required=True, help='Path to the folder containing the trained models (.pkl)')
    batch_test_args.add_argument('--f-output-path',  type=str, required=True, help='Path to the folder where the predictions (.csv) will be saved')
    batch_test_args.set_defaults(func=batch_test)
    
    # Prequential parameters
    prequential_args = subparsers.add_parser('prequential', help='Test and update a model on a stream of signatures (test-then-train)')
    prequential_args.add_argument('--file-number',  type=int, required=True, help='Number of the model and test files to process')
    prequential_args.add_argument('--n-ref',  type=int, required=True, help='Number of reference signatures per user')
    prequential_args.add_argument('--f-model-path',  type=str,  required=True, help='Path to the folder containing the trained models (.pkl)')
    prequential_args.add_argument('--f-output-path',  type=str,  required=True, help='Path to the folder where the predictions (.csv) and the run information (.json) will be saved')
    prequential_args.add_argument('--chunk-size',  type=int,  required=True, help='Number of signatures (genuine and random forgeries) the system waits for before updating the model')
    prequential_args.add_argument('--seed',  type=int,  default=42, help='Seed for reproducibility (stream order and model update). Default is 42.')
    prequential_args.add_argument('--f-test-path',  nargs='+', required=True, help='One or more paths to folders containing .npz dissimilarity test files. If more than one, the datasets are combined in the same stream.')
    prequential_args.add_argument('--stream-order', choices=['sequential', 'random'], default='sequential', help='Order of the signatures in the stream. Default is sequential.')
    prequential_args.add_argument('--labeling-budget', type=float, default=1.0, help='Proportion of the signatures of each chunk to be labeled and used to update the model (0 < labeling budget <= 1). Default is 1.0 (fully labeled).')
    prequential_args.add_argument('--query-strategy', type=str, default='shsv.util.RandomShsvN', 
                                  help='Full import path of the query strategy class used to select the signatures to be labeled when the labeling budget is lower than 1: '
                                       'shsv.util.RandomShsvN (random sampling), shsv.util.DistanceBasedSamplingN (hyperplane distance) or shsv.util.KdnSamplingN (k-Disagreeing Neighbors). '
                                       'Use shsv.util.Dummy to never update the model (static baseline). Default is shsv.util.RandomShsvN.')
    prequential_args.add_argument('--query-strategy-params', type=str, nargs='*', 
                                  help='Parameters of the query strategy class in key=value format. '
                                       'Ex: --query-strategy-params data_path=/path/to/training_file.npz k=7 (KdnSamplingN)')
    prequential_args.set_defaults(func=prequential)
    
    args = main_parser.parse_args()
    args.func(args)
