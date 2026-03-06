import os
import re
import itertools
import pandas as pd
import string
from . import model as m

class DFT_Molset:

    def __init__(self):
        self.dir = 'data/DFT/'
        self.molecules_data = self.set_molecules_data()
        self.molecules_list = list(self.molecules_data.keys())

    def set_molecules_data(self):
        data = {}
        for filename in os.listdir(self.dir):
            M = []
            F = []
            I = []

            for line in open(self.dir + filename, 'r').readlines():
                if 'Mode:' in line:
                    M.append(re.findall(r"[-+]?\d*\.\d+|\d+", line))  #)
                elif 'Frequency:' in line:                            #)
                    F.append(re.findall(r"[-+]?\d*\.\d+|\d+", line))  # }find floats in line using regex
                elif 'IR Intens:' in line:                            #)
                    I.append(re.findall(r"[-+]?\d*\.\d+|\d+", line))  #)

            modes = list(itertools.chain.from_iterable(M))
            freqs = list(itertools.chain.from_iterable(F))
            IR_int = list(itertools.chain.from_iterable(I))

            data[str(filename).strip('.out')] = {}
            for i in range(len(modes)):
                data[str(filename).strip('.out')][i] = [round(float(freqs[i]), 0), float(IR_int[i])]

        return data


class QASoft_Molset:

    def __init__(self):
        self.names_table = pd.read_csv("data/QAsoft/QAsoft_names.csv")
        self.data = {}

        self.generate_dataset()

    def generate_dataset(self):
        alphabet = list(string.ascii_uppercase)
        resolutions = {'Q': 0.25, 'H': 0.5, 'N': 1, 'T': 2}
        concentrations = {'X': 10, 'Z': 100, 'K': 1000}

        def get_spectral_data(file):
            spectrum_name = self.names_table[file[0]][alphabet.index(file[1])]
            spectrum_resolution = resolutions.get(file[2])
            spectrum_concentration = concentrations.get(file[3])
            return f'{spectrum_name}, res: {spectrum_resolution} cm-1, {spectrum_concentration} ppm-meters'

        for file in os.listdir("data/QAsoft/"):
            if ".csv" not in file:
                self.data[get_spectral_data(file)] = file


class FPI_molset:

    def __init__(self):
        self.molecules_data = {}

        self.size = 0

        self.generate_dataset()
        self.molecules_list = list(self.molecules_data.keys())

    def generate_dataset(self):
        for file in os.listdir("data/FPI/"):
            if ".jpg" not in file:
                s = re.split("_", file)
                if "Lab" in s[3] or "N2" in s[3]:
                    mol = re.split("-", s[3])[0].replace(".txt", "")
                    conc = "pure"
                else:
                    mol = re.split("-", s[3])[0]
                    conc = re.split("-", s[3])[1]
                n = s[1]

                if mol not in list(self.molecules_data.keys()):
                    self.molecules_data[mol] = {}

                if conc not in list(self.molecules_data.get(mol).keys()):
                    self.molecules_data.get(mol)[conc] = {}

                if n not in list(self.molecules_data.get(mol).get(conc).keys()):
                    self.molecules_data.get(mol).get(conc)[n] = {}

                self.molecules_data.get(mol).get(conc).get(n)['file'] = file
                self.size += 1

