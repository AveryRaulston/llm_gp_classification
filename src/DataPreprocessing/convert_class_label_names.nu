#!/usr/bin/nu
# Purpose: Replaces original column name for class labels with 'label' for all .csv files
# Note: ./convert_to_csv.nu MUST be ran first

let DATA_DIR = '../../datasets/Holding/Classification/'

# record of base file name to original column name for class labels
let CURRENT_LABEL = {
  breast_cancer.csv: 'Class',
  compas.csv: 'two_year_recid',
  dataset_31_credit-g.csv: 'class',
  dataset_37_diabetes.csv: 'class',
  dataset_53_heart-statlog.csv: 'class',
  liver.csv: 'Class',
  vehicle.csv: 'binaryClass',
}

def replace_label_name [file: string] {
  let data = open $file
  let key = $file | path basename
  let original_name = $CURRENT_LABEL | get $key
  $data | rename --column {$original_name : 'labels'} | save $file -f
}

def main [] {
  let files = ls $DATA_DIR | get name
  $files | each {|file| replace_label_name $file}
}
