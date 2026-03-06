import os
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score
import random
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths
from scipy.optimize import curve_fit
import math
import re

class Neural_Network:

    def __init__(self, type):
        self.type = type
        self.training_rounds = 0

        self.model_select()

    def model_select(self):
        if self.type == 'Logistic Regression':
            self.NN = LogisticRegression(warm_start=True,
                                         random_state=0,
                                         max_iter=150,
                                         solver='lbfgs',
                                         class_weight='balanced',
                                         penalty='l2')

        elif self.type == 'Perceptron':
            self.NN = Perceptron(warm_start=True,
                                 random_state=0,
                                 max_iter=150,
                                 class_weight='balanced')

    def train(self, data):
        self.NN.fit(X=data['X'], y=data['y'])
        return self.NN.score(data['X'], data['y'])

    def test(self, type, data):
        if type == 'Single':
            P = {}
            i = 0
            for item in self.NN.classes_:
                P[item] = round(self.NN.predict_proba(data.values.reshape(1, -1))[0].tolist()[i], 4)
                i += 1
            P['Predicted class'] = self.NN.predict(data.values.reshape(1, -1))

            return P

        elif type == 'Batch':
            P = self.NN.predict(X=data['X'])

            self.F1 = f1_score(data['y'], P, average='micro')
            self.cm = confusion_matrix(data['y'], P, labels=self.NN.classes_)
            self.CMD = ConfusionMatrixDisplay(confusion_matrix=self.cm, display_labels=self.NN.classes_)

            return P

class DFT_Spectrum:

    def __init__(self, mol, mol_modes, parameters):
        self.mol = mol
        self.modes_data = mol_modes
        self.spectrum_parameters = parameters

        ##Calculate spectrum graph##
        self.drifted_modes = self.apply_drift()
        self.spectrum_data = pd.DataFrame()
        self.generate_spectrum_line()
        self.add_noise()
        self.spectrum_data['input'] = self.spectrum_data['noisy spectrum'] / max(self.spectrum_data['noisy spectrum'])
        self.spectrum_data['plot'] = -self.spectrum_data['input']
        self.spectrum_data['Spectrum'] = -self.spectrum_data['noisy spectrum']
        self.spectrum_data['Molecule'] = self.mol

    def apply_drift(self):
        data = {}
        for key in self.modes_data:
            data[key] = [self.modes_data[key][0] + (self.spectrum_parameters.get('Drift') * 3600), self.modes_data[key][1]] #Applies a percentage of the whole scale (3600) as drift

        return data

    def generate_spectrum_line(self):
        self.spectrum_data['WN (cm-1)'] = np.arange(400, 4000, 1)

        def gauss(list, std):
            U = np.arange(400, 4000, 1)
            V = []

            for u in U:
                v = list[1] / (std * np.sqrt(2 * np.pi)) * np.exp(-(u - list[0]) ** 2 / (2 * std ** 2))
                V.append(round(v, 6))

            return V

        for key in self.drifted_modes:
            self.spectrum_data[key] = gauss(self.drifted_modes.get(key), self.spectrum_parameters.get('STD'))

        self.spectrum_data['spectrum'] = self.spectrum_data.drop('WN (cm-1)', axis=1).sum(axis=1)
        self.spectrum_data['neg spectrum'] = - self.spectrum_data['spectrum']

    def add_noise(self):
        noisy_spectrum = []
        max_noise = self.spectrum_parameters.get('Noise') * max(self.spectrum_data['spectrum'])
        lo = 0.0
        hi = max(0.0, max_noise)
        for i in range(len(self.spectrum_data)):
            # data['noisy spectrum'][i] = data['humid spectrum'][i] + random.uniform(0.01, max_noise)
            # noisy_spectrum.append(self.spectrum_data.get('spectrum')[i] + random.uniform(0.01, max_noise))
            noisy_spectrum.append(self.spectrum_data['spectrum'][i] + random.uniform(lo, hi))
        self.spectrum_data['noisy spectrum'] = noisy_spectrum
        self.spectrum_data['neg noisy spectrum'] = -self.spectrum_data['noisy spectrum']

    def add_water(self): #TODO Implement adding humidity interference in the spectrum
        pass

class Spectrum_parameters:

    def __init__(self, parameters, operation_type, data_type):
        self.parameters = parameters
        self.type = operation_type
        self.data_type = data_type

        self.spect_parameters = {}

        if self.data_type == 'DFT':
            batch_line = self.parameters.dft_batch_parameters_lines
            single_line = self.parameters.dft_single_parameters_lines
            key = 'STD'
            min = 'Std min'
            max = 'Std max'
        elif self.data_type == 'SYN FPI':
            batch_line = self.parameters.fpi_batch_parameters_lines
            single_line = self.parameters.fpi_single_parameters_lines
            key = 'Concentration'
            min = 'Concentration min'
            max = 'Concentration max'

        if operation_type == 'batch':
            self.spect_parameters = {
                # key: random.randint(eval(batch_line.get(min).text()), # key = 'STD'
                #                       eval(batch_line.get(max).text())),
                'Noise': round(
                    random.uniform(0.001, eval(batch_line.get('Noise level').text())), 4),
                'Drift': random.uniform(-eval(batch_line.get('Drift +/- (%)').text()),
                                        eval(batch_line.get('Drift +/- (%)').text()))}
        elif operation_type == 'single':
            self.spect_parameters = {
                key: eval(single_line.get(key).text()), #key = 'Concentration'
                'Noise': eval(single_line.get('Noise level').text()),
                'Drift': eval(single_line.get('Drift (%)').text())}


class QASoft_Spectrum:

    def __init__(self, file):
        self.file = file
        self.spectrum_data = pd.DataFrame()

        self.generate_spectrum()

    def generate_spectrum(self):
        trim = 100
        header = pd.read_csv("data/QAsoft/" + self.file, names=['Params'], nrows=6)
        data = pd.read_csv("data/QAsoft/" + self.file, names=['data'], skiprows=6 + trim)
        data.drop(data.tail(1 + trim).index, inplace=True)
        data['data'] = pd.to_numeric(data['data'])

        if header["Params"][1] < header["Params"][2]:
            x_min = header["Params"][1]
            x_max = header["Params"][2]
        elif header["Params"][1] > header["Params"][2]:
            x_min = header["Params"][2]
            x_max = header["Params"][1]

        self.spectrum_data['WN (cm-1)'] = np.linspace(x_min, x_max, int(header["Params"][0]) - 2 * trim)
        self.spectrum_data['Spectrum'] = -data['data'] / max(data['data'])


class FPI_data_spectrum:

    def __init__(self, file):
        self.file = file
        self.spectrum_data = pd.DataFrame()

        self.generate_spectrum()

    def generate_spectrum(self):
        data = pd.read_csv("data/FPI/" + self.file, skiprows=24, delimiter="\t", encoding_errors='ignore')
        self.spectrum_data['WN (cm-1)'] = 1e7/data['wavelength [nm]']
        self.spectrum_data['Spectrum'] = data['signal [mV]']
        self.spectrum_data['input'] = self.spectrum_data['Spectrum']

class XP_FPI_batch:

    def __init__(self, molset):
        self.molset = molset
        self.molecules_batch = {}
        for key in self.molset.molecules_data:
            if key != 'N2':
                self.molecules_batch[key] = 0

        self.produce_batch()

        self.batch_size = 0
        for key in self.molecules_batch:
            self.batch_size = self.batch_size + self.molecules_batch[key]

    def produce_batch(self):
        X = []
        y = []

        for file in os.listdir("data/FPI/"):
            if "N2" not in file and "LabAmbAir" not in file and "jpg" not in file:
                s = re.split("_", file)
                mol = re.split("-", s[3])[0]
                conc = re.split("-", s[3])[1]
                self.molecules_batch[mol] += 1
                S = FPI_data_spectrum(file)

                X.append(S.spectrum_data['input'])
                y.append(mol)
        X = np.array(X)  # Spectra
        y = np.array(y)  # Molecule labels

        self.batch = {'X': X, 'y': y}

class FPI_synthetic_spectrum:

    def __init__(self, molecule, parameters, concentration, calibrations, baseline_file):
        self.mol = molecule
        self.parameters = parameters
        self.conc = concentration
        self.cals = calibrations
        self.baseline = pd.read_csv("data/FPI/" + baseline_file, skiprows=24, delimiter="\t", encoding_errors='ignore')
        self.baseline['WN (cm-1)'] = 1e7/self.baseline['wavelength [nm]']

        self.spectrum_data = pd.DataFrame()

        self.generate_Y()

    def generate_Y(self):
        drift = self.parameters.get('Drift')
        noise = self.parameters.get('Noise')

        def f(x, a, b):
            return a * x + b

        c_min = 0
        c_max = 0
        for i in range(len(self.cals['CvsH']['Concentration'])):
            if self.cals['CvsH']['Concentration'][i] < self.conc:
                c_min = i
            else:
                c_max = i
                break

        x = [self.cals['CvsH']['Concentration'][c_min], self.cals['CvsH']['Concentration'][c_max]]
        y_H = [self.cals['CvsH']['Heights'][c_min], self.cals['CvsH']['Heights'][c_max]]
        y_W = [self.cals['CvsW']['Widths'][c_min], self.cals['CvsW']['Widths'][c_max]]

        fit_H, _ = curve_fit(f, x, y_H)
        fit_W, _ = curve_fit(f, x, y_W)

        coef = 2 * math.sqrt(2 * np.log(2)) # Coeficient to convert FWHM into STD in Gaussian curve calculation

        P = self.cals['CvsP']['Positions'][c_max]
        H = fit_H[0] * self.conc + fit_H[1]
        W = fit_W[0] * self.conc + fit_W[1]
        W = W / coef

        X = np.arange(0, len(self.baseline['WN (cm-1)']), 1)

        Y = np.ones(len(self.baseline['WN (cm-1)']))
        a = 1
        b = 100000
        i = random.randint(a, b)
        pres = 0.01

        z = 0

        while not H - H * pres <= (self.baseline['signal [mV]'] - Y)[P] <= H + H * pres:
            Y = i / (W * np.sqrt(2 * np.pi)) * np.exp(-(X - P) ** 2 / (2 * W ** 2))
            if (self.baseline['signal [mV]'] - Y)[P] < H:
                b = i
            elif (self.baseline['signal [mV]'] - Y)[P] > H:
                a = i

            z += 1
            if z >= 30:
                Y = np.ones(len(self.baseline['WN (cm-1)']))
                print(f'Blocked for {self.mol}, {self.conc} ppm')
                break

            i = random.randint(a, b)


        self.spectrum_data['WN (cm-1)'] = self.baseline['WN (cm-1)']
        self.spectrum_data['Spectrum'] = self.baseline['signal [mV]'] - Y
        self.spectrum_data['input'] = self.spectrum_data['Spectrum']


class Spectrum_Scaler:

    def __init__(self, spectrum_data):
        self.spectrum_data = spectrum_data

        self.scale_spectrum()

    def scale_spectrum(self):
        res = self.spectrum_data['WN (cm-1)'].iloc[1] - self.spectrum_data['WN (cm-1)'].iloc[0]

        U = np.arange(400, 4000, 1)

        head = np.arange(U[0], self.spectrum_data['WN (cm-1)'].iloc[0], res)
        tail = np.arange(self.spectrum_data['WN (cm-1)'].iloc[-1], U[-1], res)

        V = np.concatenate((head, self.spectrum_data['WN (cm-1)'], tail))
        W = np.concatenate((np.zeros(len(head)), self.spectrum_data['Spectrum'], np.zeros(len(tail))))

        Y = np.zeros(len(U))

        for i, u in enumerate(U):
            Y[i] = W[np.abs(V - u).argmin()]

        self.spectrum_scaled = pd.DataFrame({'WN (cm-1)': U, 'Spectrum': Y, 'input': -Y})


class Data_batch:

    def __init__(self, parameters, window, molset, data_type):

        self.parameters = parameters
        self.win = window

        if data_type == 'SYN FPI':
            self.molset = molset['FPI']
        else:
            self.molset = molset['DFT']

        self.data_type = data_type

        self.molecules_batch = {}
        for key in self.molset.molecules_data:
            if key != 'N2':
                self.molecules_batch[key] = 0

        self.sp = Spectrum_parameters(self.parameters, 'batch', self.data_type)

        self.produce_data_batch()

    def produce_data_batch(self):
        if self.data_type == 'DFT':
            batch_line = self.parameters.dft_batch_parameters_lines
        elif self.data_type == 'SYN FPI':
            batch_line = self.parameters.fpi_batch_parameters_lines

        X = []
        y = []

        def process(mol):
            self.win.set_image(mol)
            self.molecules_batch[mol] += 1

            if self.data_type == 'DFT':
                conc = 1
                S = DFT_Spectrum(mol, self.molset.molecules_data.get(mol), self.sp.spect_parameters)
            elif self.data_type == 'SYN FPI':
                cal = self.molset.molecules_data[mol]['Calibrations']
                c_min = min(self.molset.molecules_data[mol]['Calibrations']['CvsH']['Concentration'])
                c_max = max(self.molset.molecules_data[mol]['Calibrations']['CvsH']['Concentration'])
                conc = random.randint(c_min, c_max)
                S = FPI_synthetic_spectrum(mol, self.sp.spect_parameters, conc, cal, self.win.fpi_fit_baseline_slct.currentText())

            spectra = {'Spectrum': S.spectrum_data, "Molecule": mol, "Concentration": conc}
            self.win.clear_graph()
            self.win.plot_main(spectra)

            X.append(S.spectrum_data['input'])
            y.append(mol)
            # self.win.set_log_text(f'molecule: {mol}, concentration: {conc}')

        if self.win.balance_checkboxes.get(self.data_type).isChecked() == True:
            actual_batch_size = round(eval(batch_line.get('Batch size').text()) / len(self.molset.molecules_data.keys()), 0) * len(self.molset.molecules_data.keys())
            batch_size = 0
            mol_count = {}

            for key in self.molset.molecules_data:
                if key != 'N2':
                    mol_count[key] = round(eval(batch_line.get('Batch size').text()) / len(self.molset.molecules_data.keys()), 0)

            while batch_size != actual_batch_size:
                mol = self.molset.molecules_list[random.randint(0, len(self.molset.molecules_list) - 1)]

                if mol_count.get(mol) != 0 and mol != 'N2':
                    process(mol)

                    batch_size = batch_size + 1
                    mol_count[mol] = mol_count[mol] - 1

                    self.win.set_progress((batch_size * 100) / actual_batch_size,
                                          'Generating batch...')
        else:
            for i in range(eval(batch_line.get('Batch size').text())):
                mol = self.molset.molecules_list[random.randint(0, len(self.molset.molecules_list) - 1)]

                if mol != 'N2':
                    process(mol)

                self.win.set_progress((i * 100) / eval(batch_line.get('Batch size').text()),
                                      'Generating batch...')
        X = np.array(X) # Spectra
        y = np.array(y) # Molecule labels

        self.batch = {'X': X, 'y': y}


class Peak_finder:

    def __init__(self, data_file, baseline_file, fit_type, fit_value):
        self.data_file = data_file
        self.baseline_file = baseline_file
        self.fit_type = fit_type
        self.fit_value = fit_value

        self.peaks = {}

        self.find_peaks()

    def find_peaks(self):
        data = pd.read_csv("data/FPI/" + self.data_file, skiprows=24, delimiter="\t", encoding_errors='ignore')
        baseline = pd.read_csv("data/FPI/" + self.baseline_file, skiprows=24, delimiter="\t", encoding_errors='ignore')

        data['WN (cm-1)'] = 1e7/data['wavelength [nm]']
        data['x'] = -(data['signal [mV]'] - baseline['signal [mV]'])

        if self.fit_value != 0:
            if self.fit_type == 'Distance':
                peaks, _ = find_peaks(data['x'], distance=self.fit_value)
            elif self.fit_type == 'Width':
                peaks, _ = find_peaks(data['x'], width=self.fit_value)
            elif self.fit_type == 'Prominence':
                peaks, _ = find_peaks(data['x'], prominence=self.fit_value)
            elif self.fit_type == 'Threshold':
                peaks, _ = find_peaks(data['x'], threshold=self.fit_value)

        else:
            for i in range(15):
                peaks, _ = find_peaks(data['x'], prominence=i)
                if len(peaks) == 1:
                    break

        widths = peak_widths(data['x'], peaks, rel_height=0.5)

        self.peaks['data'] = data
        self.peaks['peaks'] = peaks
        self.peaks['widths'] = widths


