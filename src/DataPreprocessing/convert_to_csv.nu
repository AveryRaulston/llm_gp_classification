#!/usr/bin/nu

let DATA_DIR = '../../datasets/Raw/Classification/'
let RESULTS_DIR = '../../datasets/Holding/Classification/'

def main [] {
  let data_files = ls $DATA_DIR | get name
  let result_files = $data_files | each {|file| $file | str replace 'Raw' 'Holding' | str replace 'arff' 'csv'}
  let final = $data_files | zip $result_files 
  $final | each {|pair| uv run ./arff_to_csv.py $pair.0 $pair.1}
}
