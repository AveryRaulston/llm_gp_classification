#!/usr/bin/env nu

# Purpose: To run impute.py on every raw classification dataset
# PreConditions: impute.py is in the same directory as this script
#   RAW_DIR and OUTPUT_DIR are relative to this script's directory, so the
#       script can be run from any working directory
# Notes: Every .csv file in RAW_DIR is imputed and written to OUTPUT_DIR with
#           the same basename, so the keys in the comparison scripts still match
#        A dataset that fails is reported and skipped, the rest still run, and
#           the script exits with status 1 if any dataset failed

const RAW_DIR = "../../datasets/Holding/Classification"
const OUTPUT_DIR = "../../datasets/Final/Classification"

def main [] {
    let raw_dir = ($env.FILE_PWD | path join $RAW_DIR | path expand)
    let output_dir = ($env.FILE_PWD | path join $OUTPUT_DIR | path expand)
    let impute_script = ($env.FILE_PWD | path join "impute.py")

    mkdir $output_dir

    let data_files = (
        ls $raw_dir
        | where type == file and name ends-with ".csv"
        | get name
    )

    if ($data_files | is-empty) {
        print --stderr $"No .csv files found in ($raw_dir)"
        exit 1
    }

    mut failed = []
    for data_file in $data_files {
        let output_file = ($output_dir | path join ($data_file | path basename))
        let result = (^python $impute_script $data_file $output_file | complete)

        print --no-newline $result.stdout
        if $result.exit_code != 0 {
            print --stderr --no-newline $result.stderr
            $failed = ($failed | append ($data_file | path basename))
        }
    }

    print $"Wrote (($data_files | length) - ($failed | length)) of ($data_files | length) dataset\(s\) into ($output_dir)"
    if ($failed | is-not-empty) {
        print --stderr $"Failed: ($failed | str join ', ')"
        exit 1
    }
}

