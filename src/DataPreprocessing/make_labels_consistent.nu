#!/usr/bin/nu

# Purpose: To make the class lables in the liver and vehicle datasets 0 and 1 instead 
#           of 1 and 2, and N and P, respectively
# Note: ./convert_to_csv.nu AND ./convert_class_label_names.nu MUST both be ran first

const FILE1 = '../../datasets/Final/Classification/liver.csv'
const FILE2 = '../../datasets/Final/Classification/vehicle.csv'

def main [] {
  open $FILE1 | update labels {|row| if $row.labels == 1 {0} else {1}} | collect | save -f $FILE1
  open $FILE2 | update labels {|row| if $row.labels == 'N' {0} else {1}} | collect | save -f $FILE2
}
