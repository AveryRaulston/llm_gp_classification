#!/usr/bin/nu

# Purpose: To run all algorithms in this directory with all datasets located in ../../datasets/Final/Classification/
# Notes: All classification algorithms are expected to take in 2 command line arguments. The first being the data
#        file and the second being the results file.
#        Each results file is named <algorithm>_<dataset>.txt, where <algorithm> is the script name without .py
#           and <dataset> is the data file name without .csv
#        Python scripts in this directory that are not classification algorithms are listed in
#           NON_ALGORITHM_SCRIPTS and skipped
#        An (algorithm, dataset) pair is skipped if its results file already exists in RESULTS_DIR. To rerun a
#           pair, delete its results file
#        Anything a script writes to stderr (errors and warnings, e.g. a ConvergenceWarning) is printed
#        A run that fails is reported and skipped, the rest still run, and the script exits with status 1 if any
#           run failed
#        Paths are relative to the working directory, so run this from the directory it is in

const DATA_DIR = '../../datasets/Final/Classification/'
const RESULTS_DIR = '../../results/Classification/'
const NON_ALGORITHM_SCRIPTS = ["llm_client.py", "estimate_llm_gp_curves.py"]

def main [] {
  if not ($RESULTS_DIR | path exists) {
    mkdir $RESULTS_DIR
  }

  let classification_algorithm_scripts = (
    ls ./
    | where type == file and name ends-with '.py'
    | where ($it.name | path basename) not-in $NON_ALGORITHM_SCRIPTS
    | get name
  )
  let data_files = ls $DATA_DIR | where type == file and name ends-with '.csv' | get name

  # One run per (algorithm, dataset) pair, unless its results file already exists
  mut parameters = []
  mut skipped = []
  for algorithm in $classification_algorithm_scripts {
    let algorithm_name = ($algorithm | path parse | get stem)
    for data_file in $data_files {
      let dataset_name = ($data_file | path parse | get stem)
      let result_file = ($RESULTS_DIR | path join $"($algorithm_name)_($dataset_name).txt")
      if ($result_file | path exists) {
        print $"skip:   ($result_file | path basename) \(already exists\)"
        $skipped = ($skipped | append ($result_file | path basename))
      } else {
        $parameters = ($parameters | append {algorithm: $algorithm, data_file: $data_file, result_file: $result_file})
      }
    }
  }

  mut failed = []
  for run in $parameters {
    let result_name = ($run.result_file | path basename)
    let result = (^python3 $run.algorithm $run.data_file $run.result_file | complete)

    if $result.exit_code == 0 {
      print $"done:   ($result_name)"
    } else {
      print --stderr $"FAILED: ($result_name)"
      $failed = ($failed | append $result_name)
    }
    if ($result.stderr | is-not-empty) {
      print --stderr $result.stderr
    }
  }

  print $"Finished (($parameters | length) - ($failed | length)) of ($parameters | length) run\(s\) into ($RESULTS_DIR), skipped ($skipped | length) with existing results"
  if ($failed | is-not-empty) {
    print --stderr $"Failed: ($failed | str join ', ')"
    exit 1
  }
}
