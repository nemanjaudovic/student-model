#!/bin/bash

# Set the repo URL and branch
REPO_URL="https://github.com/MAGICS-LAB/DNABERT_2.git"


# Clone branch
# until git clone -b "$BRANCH" --single-branch "$REPO_URL"; do
#   echo "Git clone failed. Retrying..."
#   sleep 5 # Wait for 5 seconds before retrying
# done

# # Clone repo with recurse submodules
# until git clone --recurse-submodules "$REPO_URL"; do
#   echo "Git clone failed. Retrying..."
#   sleep 5
# done

# Clone normally
until git clone "$REPO_URL"; do
  echo "Git clone failed. Retrying..."
  sleep 5
done

echo "Git clone successful!"




