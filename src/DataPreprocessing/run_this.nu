#!/usr/bin/nu

def main [] {
  ./convert_to_csv.nu
  rm ../../datasets/Holding/Classification/compas.csv
  ./convert_class_label_names.nu
  ./impute.nu
  ./make_labels_consistent.nu
}
