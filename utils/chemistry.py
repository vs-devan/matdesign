
import re
import pandas as pd
import numpy as np


ELEMENT_DATA = {
    "H": {"symbol": "H", "name": "Hydrogen", "Z": 1, "atomic_weight": 1.0079, "val_e": 1, "ionenergy": 13.598, "el_neg_chi": 2.2, "R_vdw": 1.2, "R_cov": 0.37, "density": 9e-05},
    "He": {"symbol": "He", "name": "Helium", "Z": 2, "atomic_weight": 4.0026, "val_e": 2, "ionenergy": 24.5841, "el_neg_chi": 0.0, "R_vdw": 1.4, "R_cov": 0.32, "density": 0.000179},
    "Li": {"symbol": "Li", "name": "Lithium", "Z": 3, "atomic_weight": 6.941, "val_e": 1, "ionenergy": 5.3894, "el_neg_chi": 0.98, "R_vdw": 1.82, "R_cov": 1.34, "density": 0.535},
    "Be": {"symbol": "Be", "name": "Beryllium", "Z": 4, "atomic_weight": 9.0122, "val_e": 2, "ionenergy": 9.3279, "el_neg_chi": 1.57, "R_vdw": 0.0, "R_cov": 0.9, "density": 1.848},
    "B": {"symbol": "B", "name": "Boron", "Z": 5, "atomic_weight": 10.811, "val_e": 3, "ionenergy": 8.3018, "el_neg_chi": 2.04, "R_vdw": 0.0, "R_cov": 0.82, "density": 2.46},
    "C": {"symbol": "C", "name": "Carbon", "Z": 6, "atomic_weight": 12.0107, "val_e": 4, "ionenergy": 11.266, "el_neg_chi": 2.55, "R_vdw": 1.7, "R_cov": 0.77, "density": 2.26},
    "N": {"symbol": "N", "name": "Nitrogen", "Z": 7, "atomic_weight": 14.0067, "val_e": 5, "ionenergy": 14.5308, "el_neg_chi": 3.04, "R_vdw": 1.55, "R_cov": 0.75, "density": 0.001251},
    "O": {"symbol": "O", "name": "Oxygen", "Z": 8, "atomic_weight": 15.9994, "val_e": 6, "ionenergy": 13.6187, "el_neg_chi": 3.44, "R_vdw": 1.52, "R_cov": 0.73, "density": 0.001429},
    "F": {"symbol": "F", "name": "Fluorine", "Z": 9, "atomic_weight": 18.9984, "val_e": 7, "ionenergy": 17.4224, "el_neg_chi": 3.98, "R_vdw": 1.47, "R_cov": 0.71, "density": 0.001696},
    "Ne": {"symbol": "Ne", "name": "Neon", "Z": 10, "atomic_weight": 20.1797, "val_e": 8, "ionenergy": 21.5681, "el_neg_chi": 0.0, "R_vdw": 1.54, "R_cov": 0.69, "density": 0.0009},
    "Na": {"symbol": "Na", "name": "Sodium", "Z": 11, "atomic_weight": 22.9898, "val_e": 1, "ionenergy": 5.1407, "el_neg_chi": 0.93, "R_vdw": 2.27, "R_cov": 1.54, "density": 0.968},
    "Mg": {"symbol": "Mg", "name": "Magnesium", "Z": 12, "atomic_weight": 24.305, "val_e": 2, "ionenergy": 7.6489, "el_neg_chi": 1.31, "R_vdw": 1.73, "R_cov": 1.3, "density": 1.738},
    "Al": {"symbol": "Al", "name": "Aluminum", "Z": 13, "atomic_weight": 26.9815, "val_e": 3, "ionenergy": 5.9906, "el_neg_chi": 1.61, "R_vdw": 0.0, "R_cov": 1.18, "density": 2.7},
    "Si": {"symbol": "Si", "name": "Silicon", "Z": 14, "atomic_weight": 28.0855, "val_e": 4, "ionenergy": 8.1567, "el_neg_chi": 1.9, "R_vdw": 2.1, "R_cov": 1.11, "density": 2.33},
    "P": {"symbol": "P", "name": "Phosphorus", "Z": 15, "atomic_weight": 30.9738, "val_e": 5, "ionenergy": 10.4887, "el_neg_chi": 2.19, "R_vdw": 1.8, "R_cov": 1.06, "density": 1.823},
    "S": {"symbol": "S", "name": "Sulfur", "Z": 16, "atomic_weight": 32.065, "val_e": 6, "ionenergy": 10.3643, "el_neg_chi": 2.58, "R_vdw": 1.8, "R_cov": 1.02, "density": 1.96},
    "Cl": {"symbol": "Cl", "name": "Chlorine", "Z": 17, "atomic_weight": 35.453, "val_e": 7, "ionenergy": 12.9657, "el_neg_chi": 3.16, "R_vdw": 1.75, "R_cov": 0.99, "density": 0.003214},
    "Ar": {"symbol": "Ar", "name": "Argon", "Z": 18, "atomic_weight": 39.948, "val_e": 8, "ionenergy": 15.7641, "el_neg_chi": 0.0, "R_vdw": 1.88, "R_cov": 0.97, "density": 0.001784},
    "K": {"symbol": "K", "name": "Potassium", "Z": 19, "atomic_weight": 39.0983, "val_e": 1, "ionenergy": 4.3426, "el_neg_chi": 0.82, "R_vdw": 2.75, "R_cov": 1.96, "density": 0.856},
    "Ca": {"symbol": "Ca", "name": "Calcium", "Z": 20, "atomic_weight": 40.078, "val_e": 2, "ionenergy": 6.1149, "el_neg_chi": 1.0, "R_vdw": 0.0, "R_cov": 1.74, "density": 1.55},
    "Sc": {"symbol": "Sc", "name": "Scandium", "Z": 21, "atomic_weight": 44.9559, "val_e": 2, "ionenergy": 6.5606, "el_neg_chi": 1.36, "R_vdw": 0.0, "R_cov": 1.44, "density": 2.985},
    "Ti": {"symbol": "Ti", "name": "Titanium", "Z": 22, "atomic_weight": 47.867, "val_e": 2, "ionenergy": 6.8301, "el_neg_chi": 1.54, "R_vdw": 0.0, "R_cov": 1.36, "density": 4.507},
    "V": {"symbol": "V", "name": "Vanadium", "Z": 23, "atomic_weight": 50.9415, "val_e": 2, "ionenergy": 6.7472, "el_neg_chi": 1.63, "R_vdw": 0.0, "R_cov": 1.25, "density": 6.11},
    "Cr": {"symbol": "Cr", "name": "Chromium", "Z": 24, "atomic_weight": 51.9961, "val_e": 2, "ionenergy": 6.7679, "el_neg_chi": 1.66, "R_vdw": 0.0, "R_cov": 1.27, "density": 7.14},
    "Mn": {"symbol": "Mn", "name": "Manganese", "Z": 25, "atomic_weight": 54.938, "val_e": 2, "ionenergy": 7.4312, "el_neg_chi": 1.55, "R_vdw": 0.0, "R_cov": 1.39, "density": 7.47},
    "Fe": {"symbol": "Fe", "name": "Iron", "Z": 26, "atomic_weight": 55.845, "val_e": 2, "ionenergy": 7.908, "el_neg_chi": 1.83, "R_vdw": 0.0, "R_cov": 1.25, "density": 7.874},
    "Co": {"symbol": "Co", "name": "Cobalt", "Z": 27, "atomic_weight": 58.9332, "val_e": 2, "ionenergy": 7.8769, "el_neg_chi": 1.88, "R_vdw": 0.0, "R_cov": 1.26, "density": 8.9},
    "Ni": {"symbol": "Ni", "name": "Nickel", "Z": 28, "atomic_weight": 58.6934, "val_e": 2, "ionenergy": 7.6385, "el_neg_chi": 1.91, "R_vdw": 1.63, "R_cov": 1.21, "density": 8.908},
    "Cu": {"symbol": "Cu", "name": "Copper", "Z": 29, "atomic_weight": 63.546, "val_e": 2, "ionenergy": 7.7318, "el_neg_chi": 1.9, "R_vdw": 1.4, "R_cov": 1.38, "density": 8.92},
    "Zn": {"symbol": "Zn", "name": "Zinc", "Z": 30, "atomic_weight": 65.38, "val_e": 2, "ionenergy": 9.3901, "el_neg_chi": 1.65, "R_vdw": 1.39, "R_cov": 1.31, "density": 7.14},
    "Ga": {"symbol": "Ga", "name": "Gallium", "Z": 31, "atomic_weight": 69.723, "val_e": 3, "ionenergy": 6.0009, "el_neg_chi": 1.81, "R_vdw": 1.87, "R_cov": 1.26, "density": 5.904},
    "Ge": {"symbol": "Ge", "name": "Germanium", "Z": 32, "atomic_weight": 72.64, "val_e": 4, "ionenergy": 7.8976, "el_neg_chi": 2.01, "R_vdw": 0.0, "R_cov": 1.22, "density": 5.323},
    "As": {"symbol": "As", "name": "Arsenic", "Z": 33, "atomic_weight": 74.9216, "val_e": 5, "ionenergy": 9.815, "el_neg_chi": 2.18, "R_vdw": 1.85, "R_cov": 1.19, "density": 5.727},
    "Se": {"symbol": "Se", "name": "Selenium", "Z": 34, "atomic_weight": 78.96, "val_e": 6, "ionenergy": 9.7528, "el_neg_chi": 2.55, "R_vdw": 1.9, "R_cov": 1.16, "density": 4.819},
    "Br": {"symbol": "Br", "name": "Bromine", "Z": 35, "atomic_weight": 79.904, "val_e": 7, "ionenergy": 11.8153, "el_neg_chi": 2.96, "R_vdw": 1.85, "R_cov": 1.14, "density": 3.12},
    "Kr": {"symbol": "Kr", "name": "Krypton", "Z": 36, "atomic_weight": 83.798, "val_e": 8, "ionenergy": 14.0022, "el_neg_chi": 0.0, "R_vdw": 2.02, "R_cov": 1.1, "density": 0.00375},
    "Rb": {"symbol": "Rb", "name": "Rubidium", "Z": 37, "atomic_weight": 85.4678, "val_e": 1, "ionenergy": 4.1768, "el_neg_chi": 0.82, "R_vdw": 0.0, "R_cov": 2.11, "density": 1.532},
    "Sr": {"symbol": "Sr", "name": "Strontium", "Z": 38, "atomic_weight": 87.62, "val_e": 2, "ionenergy": 5.7004, "el_neg_chi": 0.95, "R_vdw": 0.0, "R_cov": 1.92, "density": 2.63},
    "Y": {"symbol": "Y", "name": "Yttrium", "Z": 39, "atomic_weight": 88.9059, "val_e": 2, "ionenergy": 6.2186, "el_neg_chi": 1.22, "R_vdw": 0.0, "R_cov": 1.62, "density": 4.472},
    "Zr": {"symbol": "Zr", "name": "Zirconium", "Z": 40, "atomic_weight": 91.224, "val_e": 2, "ionenergy": 6.6332, "el_neg_chi": 1.33, "R_vdw": 0.0, "R_cov": 1.48, "density": 6.511},
    "Nb": {"symbol": "Nb", "name": "Niobium", "Z": 41, "atomic_weight": 92.9064, "val_e": 2, "ionenergy": 6.7575, "el_neg_chi": 1.6, "R_vdw": 0.0, "R_cov": 1.37, "density": 8.57},
    "Mo": {"symbol": "Mo", "name": "Molybdenum", "Z": 42, "atomic_weight": 95.96, "val_e": 2, "ionenergy": 7.0892, "el_neg_chi": 2.16, "R_vdw": 0.0, "R_cov": 1.45, "density": 10.28},
    "Tc": {"symbol": "Tc", "name": "Technetium", "Z": 43, "atomic_weight": 98.0, "val_e": 2, "ionenergy": 7.2757, "el_neg_chi": 1.9, "R_vdw": 0.0, "R_cov": 1.56, "density": 11.5},
    "Ru": {"symbol": "Ru", "name": "Ruthenium", "Z": 44, "atomic_weight": 101.07, "val_e": 2, "ionenergy": 7.3587, "el_neg_chi": 2.2, "R_vdw": 0.0, "R_cov": 1.26, "density": 12.37},
    "Rh": {"symbol": "Rh", "name": "Rhodium", "Z": 45, "atomic_weight": 102.9055, "val_e": 2, "ionenergy": 7.4623, "el_neg_chi": 2.28, "R_vdw": 0.0, "R_cov": 1.35, "density": 12.45},
    "Pd": {"symbol": "Pd", "name": "Palladium", "Z": 46, "atomic_weight": 106.42, "val_e": 2, "ionenergy": 8.3329, "el_neg_chi": 2.2, "R_vdw": 1.63, "R_cov": 1.31, "density": 12.023},
    "Ag": {"symbol": "Ag", "name": "Silver", "Z": 47, "atomic_weight": 107.8682, "val_e": 2, "ionenergy": 7.5763, "el_neg_chi": 1.93, "R_vdw": 1.72, "R_cov": 1.53, "density": 10.49},
    "Cd": {"symbol": "Cd", "name": "Cadmium", "Z": 48, "atomic_weight": 112.411, "val_e": 2, "ionenergy": 8.9962, "el_neg_chi": 1.69, "R_vdw": 1.58, "R_cov": 1.48, "density": 8.65},
    "In": {"symbol": "In", "name": "Indium", "Z": 49, "atomic_weight": 114.818, "val_e": 3, "ionenergy": 5.7833, "el_neg_chi": 1.78, "R_vdw": 1.93, "R_cov": 1.44, "density": 7.31},
    "Sn": {"symbol": "Sn", "name": "Tin", "Z": 50, "atomic_weight": 118.71, "val_e": 4, "ionenergy": 7.3483, "el_neg_chi": 1.96, "R_vdw": 2.17, "R_cov": 1.41, "density": 7.31},
    "Sb": {"symbol": "Sb", "name": "Antimony", "Z": 51, "atomic_weight": 121.76, "val_e": 5, "ionenergy": 8.6438, "el_neg_chi": 2.05, "R_vdw": 0.0, "R_cov": 1.38, "density": 6.697},
    "Te": {"symbol": "Te", "name": "Tellurium", "Z": 52, "atomic_weight": 127.6, "val_e": 6, "ionenergy": 9.0066, "el_neg_chi": 2.1, "R_vdw": 2.06, "R_cov": 1.35, "density": 6.24},
    "I": {"symbol": "I", "name": "Iodine", "Z": 53, "atomic_weight": 126.9045, "val_e": 7, "ionenergy": 10.4472, "el_neg_chi": 2.66, "R_vdw": 1.98, "R_cov": 1.33, "density": 4.94},
    "Xe": {"symbol": "Xe", "name": "Xenon", "Z": 54, "atomic_weight": 131.293, "val_e": 8, "ionenergy": 12.1262, "el_neg_chi": 0.0, "R_vdw": 2.16, "R_cov": 1.3, "density": 0.0059},
    "Cs": {"symbol": "Cs", "name": "Cesium", "Z": 55, "atomic_weight": 132.9055, "val_e": 1, "ionenergy": 3.897, "el_neg_chi": 0.79, "R_vdw": 0.0, "R_cov": 2.25, "density": 1.879},
    "Ba": {"symbol": "Ba", "name": "Barium", "Z": 56, "atomic_weight": 137.327, "val_e": 2, "ionenergy": 5.2132, "el_neg_chi": 0.89, "R_vdw": 0.0, "R_cov": 1.98, "density": 3.51},
    "La": {"symbol": "La", "name": "Lanthanum", "Z": 57, "atomic_weight": 138.9055, "val_e": 2, "ionenergy": 5.576, "el_neg_chi": 1.1, "R_vdw": 0.0, "R_cov": 1.69, "density": 6.146},
    "Ce": {"symbol": "Ce", "name": "Cerium", "Z": 58, "atomic_weight": 140.116, "val_e": 2, "ionenergy": 5.5345, "el_neg_chi": 1.12, "R_vdw": 0.0, "R_cov": 0.0, "density": 6.689},
    "Pr": {"symbol": "Pr", "name": "Praseodymium", "Z": 59, "atomic_weight": 140.9076, "val_e": 2, "ionenergy": 5.462, "el_neg_chi": 1.13, "R_vdw": 0.0, "R_cov": 0.0, "density": 6.64},
    "Nd": {"symbol": "Nd", "name": "Neodymium", "Z": 60, "atomic_weight": 144.242, "val_e": 2, "ionenergy": 5.5242, "el_neg_chi": 1.14, "R_vdw": 0.0, "R_cov": 0.0, "density": 7.01},
    "Pm": {"symbol": "Pm", "name": "Promethium", "Z": 61, "atomic_weight": 145.0, "val_e": 2, "ionenergy": 5.5967, "el_neg_chi": 1.13, "R_vdw": 0.0, "R_cov": 0.0, "density": 7.264},
    "Sm": {"symbol": "Sm", "name": "Samarium", "Z": 62, "atomic_weight": 150.36, "val_e": 2, "ionenergy": 5.6485, "el_neg_chi": 1.17, "R_vdw": 0.0, "R_cov": 0.0, "density": 7.353},
    "Eu": {"symbol": "Eu", "name": "Europium", "Z": 63, "atomic_weight": 151.964, "val_e": 2, "ionenergy": 5.6693, "el_neg_chi": 1.2, "R_vdw": 0.0, "R_cov": 0.0, "density": 5.244},
    "Gd": {"symbol": "Gd", "name": "Gadolinium", "Z": 64, "atomic_weight": 157.25, "val_e": 2, "ionenergy": 6.146, "el_neg_chi": 1.2, "R_vdw": 0.0, "R_cov": 0.0, "density": 7.901},
    "Tb": {"symbol": "Tb", "name": "Terbium", "Z": 65, "atomic_weight": 158.9254, "val_e": 2, "ionenergy": 5.8662, "el_neg_chi": 1.2, "R_vdw": 0.0, "R_cov": 0.0, "density": 8.219},
    "Dy": {"symbol": "Dy", "name": "Dysprosium", "Z": 66, "atomic_weight": 162.5, "val_e": 2, "ionenergy": 5.9387, "el_neg_chi": 1.22, "R_vdw": 0.0, "R_cov": 0.0, "density": 8.551},
    "Ho": {"symbol": "Ho", "name": "Holmium", "Z": 67, "atomic_weight": 164.9303, "val_e": 2, "ionenergy": 6.0217, "el_neg_chi": 1.23, "R_vdw": 0.0, "R_cov": 0.0, "density": 8.795},
    "Er": {"symbol": "Er", "name": "Erbium", "Z": 68, "atomic_weight": 167.259, "val_e": 2, "ionenergy": 6.1046, "el_neg_chi": 1.24, "R_vdw": 0.0, "R_cov": 0.0, "density": 9.066},
    "Tm": {"symbol": "Tm", "name": "Thulium", "Z": 69, "atomic_weight": 168.9342, "val_e": 2, "ionenergy": 6.1875, "el_neg_chi": 1.25, "R_vdw": 0.0, "R_cov": 0.0, "density": 9.321},
    "Yb": {"symbol": "Yb", "name": "Ytterbium", "Z": 70, "atomic_weight": 173.054, "val_e": 2, "ionenergy": 6.2497, "el_neg_chi": 1.1, "R_vdw": 0.0, "R_cov": 0.0, "density": 6.57},
    "Lu": {"symbol": "Lu", "name": "Lutetium", "Z": 71, "atomic_weight": 174.9668, "val_e": 2, "ionenergy": 5.4309, "el_neg_chi": 1.27, "R_vdw": 0.0, "R_cov": 1.6, "density": 9.841},
    "Hf": {"symbol": "Hf", "name": "Hafnium", "Z": 72, "atomic_weight": 178.49, "val_e": 2, "ionenergy": 6.8301, "el_neg_chi": 1.3, "R_vdw": 0.0, "R_cov": 1.5, "density": 13.31},
    "Ta": {"symbol": "Ta", "name": "Tantalum", "Z": 73, "atomic_weight": 180.9479, "val_e": 2, "ionenergy": 7.8872, "el_neg_chi": 1.5, "R_vdw": 0.0, "R_cov": 1.38, "density": 16.65},
    "W": {"symbol": "W", "name": "Tungsten", "Z": 74, "atomic_weight": 183.84, "val_e": 2, "ionenergy": 7.9805, "el_neg_chi": 2.36, "R_vdw": 0.0, "R_cov": 1.46, "density": 19.25},
    "Re": {"symbol": "Re", "name": "Rhenium", "Z": 75, "atomic_weight": 186.207, "val_e": 2, "ionenergy": 7.8769, "el_neg_chi": 1.9, "R_vdw": 0.0, "R_cov": 1.59, "density": 21.02},
    "Os": {"symbol": "Os", "name": "Osmium", "Z": 76, "atomic_weight": 190.23, "val_e": 2, "ionenergy": 8.706, "el_neg_chi": 2.2, "R_vdw": 0.0, "R_cov": 1.28, "density": 22.61},
    "Ir": {"symbol": "Ir", "name": "Iridium", "Z": 77, "atomic_weight": 192.217, "val_e": 2, "ionenergy": 9.1206, "el_neg_chi": 2.2, "R_vdw": 0.0, "R_cov": 1.37, "density": 22.65},
    "Pt": {"symbol": "Pt", "name": "Platinum", "Z": 78, "atomic_weight": 195.084, "val_e": 2, "ionenergy": 9.0169, "el_neg_chi": 2.28, "R_vdw": 1.75, "R_cov": 1.28, "density": 21.09},
    "Au": {"symbol": "Au", "name": "Gold", "Z": 79, "atomic_weight": 196.9666, "val_e": 2, "ionenergy": 9.2242, "el_neg_chi": 2.54, "R_vdw": 1.66, "R_cov": 1.44, "density": 19.3},
    "Hg": {"symbol": "Hg", "name": "Mercury", "Z": 80, "atomic_weight": 200.59, "val_e": 2, "ionenergy": 10.4369, "el_neg_chi": 2.0, "R_vdw": 1.55, "R_cov": 1.49, "density": 13.534},
    "Tl": {"symbol": "Tl", "name": "Thallium", "Z": 81, "atomic_weight": 204.3833, "val_e": 3, "ionenergy": 6.1046, "el_neg_chi": 2.04, "R_vdw": 1.96, "R_cov": 1.48, "density": 11.85},
    "Pb": {"symbol": "Pb", "name": "Lead", "Z": 82, "atomic_weight": 207.2, "val_e": 4, "ionenergy": 7.4208, "el_neg_chi": 2.33, "R_vdw": 2.02, "R_cov": 1.47, "density": 11.34},
    "Bi": {"symbol": "Bi", "name": "Bismuth", "Z": 83, "atomic_weight": 208.9804, "val_e": 5, "ionenergy": 7.2861, "el_neg_chi": 2.02, "R_vdw": 0.0, "R_cov": 1.46, "density": 9.78},
    "Po": {"symbol": "Po", "name": "Polonium", "Z": 84, "atomic_weight": 209.0, "val_e": 6, "ionenergy": 8.4158, "el_neg_chi": 2.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 9.196},
    "At": {"symbol": "At", "name": "Astatine", "Z": 85, "atomic_weight": 210.0, "val_e": 7, "ionenergy": 9.5352, "el_neg_chi": 2.2, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Rn": {"symbol": "Rn", "name": "Radon", "Z": 86, "atomic_weight": 222.0, "val_e": 8, "ionenergy": 10.7478, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 1.45, "density": 0.00973},
    "Fr": {"symbol": "Fr", "name": "Francium", "Z": 87, "atomic_weight": 223.0, "val_e": 1, "ionenergy": 3.9384, "el_neg_chi": 0.7, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Ra": {"symbol": "Ra", "name": "Radium", "Z": 88, "atomic_weight": 226.0, "val_e": 2, "ionenergy": 5.2754, "el_neg_chi": 0.9, "R_vdw": 0.0, "R_cov": 0.0, "density": 5.0},
    "Ac": {"symbol": "Ac", "name": "Actinium", "Z": 89, "atomic_weight": 227.0, "val_e": 2, "ionenergy": 5.1718, "el_neg_chi": 1.1, "R_vdw": 0.0, "R_cov": 0.0, "density": 10.07},
    "Th": {"symbol": "Th", "name": "Thorium", "Z": 90, "atomic_weight": 232.0381, "val_e": 2, "ionenergy": 6.0838, "el_neg_chi": 1.3, "R_vdw": 0.0, "R_cov": 0.0, "density": 11.724},
    "Pa": {"symbol": "Pa", "name": "Protactinium", "Z": 91, "atomic_weight": 231.0359, "val_e": 2, "ionenergy": 5.8869, "el_neg_chi": 1.5, "R_vdw": 0.0, "R_cov": 0.0, "density": 15.37},
    "U": {"symbol": "U", "name": "Uranium", "Z": 92, "atomic_weight": 238.0289, "val_e": 2, "ionenergy": 6.1979, "el_neg_chi": 1.38, "R_vdw": 1.86, "R_cov": 0.0, "density": 19.05},
    "Np": {"symbol": "Np", "name": "Neptunium", "Z": 93, "atomic_weight": 237.0, "val_e": 2, "ionenergy": 6.2704, "el_neg_chi": 1.36, "R_vdw": 0.0, "R_cov": 0.0, "density": 20.45},
    "Pu": {"symbol": "Pu", "name": "Plutonium", "Z": 94, "atomic_weight": 244.0, "val_e": 2, "ionenergy": 6.0631, "el_neg_chi": 1.28, "R_vdw": 0.0, "R_cov": 0.0, "density": 19.816},
    "Am": {"symbol": "Am", "name": "Americium", "Z": 95, "atomic_weight": 243.0, "val_e": 2, "ionenergy": 5.9906, "el_neg_chi": 1.3, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Cm": {"symbol": "Cm", "name": "Curium", "Z": 96, "atomic_weight": 247.0, "val_e": 2, "ionenergy": 6.0217, "el_neg_chi": 1.3, "R_vdw": 0.0, "R_cov": 0.0, "density": 13.51},
    "Bk": {"symbol": "Bk", "name": "Berkelium", "Z": 97, "atomic_weight": 247.0, "val_e": 2, "ionenergy": 6.2289, "el_neg_chi": 1.3, "R_vdw": 0.0, "R_cov": 0.0, "density": 14.78},
    "Cf": {"symbol": "Cf", "name": "Californium", "Z": 98, "atomic_weight": 251.0, "val_e": 2, "ionenergy": 6.3015, "el_neg_chi": 1.3, "R_vdw": 0.0, "R_cov": 0.0, "density": 15.1},
    "Es": {"symbol": "Es", "name": "Einsteinium", "Z": 99, "atomic_weight": 252.0, "val_e": 2, "ionenergy": 6.4155, "el_neg_chi": 1.3, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Fm": {"symbol": "Fm", "name": "Fermium", "Z": 100, "atomic_weight": 257.0, "val_e": 2, "ionenergy": 6.4984, "el_neg_chi": 1.3, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Md": {"symbol": "Md", "name": "Mendelevium", "Z": 101, "atomic_weight": 258.0, "val_e": 2, "ionenergy": 6.5813, "el_neg_chi": 1.3, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "No": {"symbol": "No", "name": "Nobelium", "Z": 102, "atomic_weight": 259.0, "val_e": 2, "ionenergy": 6.6539, "el_neg_chi": 1.3, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Lr": {"symbol": "Lr", "name": "Lawrencium", "Z": 103, "atomic_weight": 262.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 1.3, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Rf": {"symbol": "Rf", "name": "Rutherfordium", "Z": 104, "atomic_weight": 267.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Db": {"symbol": "Db", "name": "Dubnium", "Z": 105, "atomic_weight": 268.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Sg": {"symbol": "Sg", "name": "Seaborgium", "Z": 106, "atomic_weight": 271.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Bh": {"symbol": "Bh", "name": "Bohrium", "Z": 107, "atomic_weight": 272.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Hs": {"symbol": "Hs", "name": "Hassium", "Z": 108, "atomic_weight": 270.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Mt": {"symbol": "Mt", "name": "Meitnerium", "Z": 109, "atomic_weight": 276.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Ds": {"symbol": "Ds", "name": "Darmstadtium", "Z": 110, "atomic_weight": 281.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Rg": {"symbol": "Rg", "name": "Roentgenium", "Z": 111, "atomic_weight": 280.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Cn": {"symbol": "Cn", "name": "Copernicium", "Z": 112, "atomic_weight": 285.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Nh": {"symbol": "Nh", "name": "Nihonium", "Z": 113, "atomic_weight": 284.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Fl": {"symbol": "Fl", "name": "Flerovium", "Z": 114, "atomic_weight": 289.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Mc": {"symbol": "Mc", "name": "Moscovium", "Z": 115, "atomic_weight": 288.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Lv": {"symbol": "Lv", "name": "Livermorium", "Z": 116, "atomic_weight": 293.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Ts": {"symbol": "Ts", "name": "Tennessine", "Z": 117, "atomic_weight": 294.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
    "Og": {"symbol": "Og", "name": "Oganesson", "Z": 118, "atomic_weight": 294.0, "val_e": 2, "ionenergy": 0.0, "el_neg_chi": 0.0, "R_vdw": 0.0, "R_cov": 0.0, "density": 0.0},
}

NAME_TO_SYMBOL = {v["name"].lower(): k for k, v in ELEMENT_DATA.items()}

def parse_formula(formula: str) -> dict:
    def parse_helper(s: str) -> dict:
        counts = {}
        i = 0
        n = len(s)
        while i < n:
            if s[i] == "(":
                bracket_level = 1
                j = i + 1
                while j < n:
                    if s[j] == "(":
                        bracket_level += 1
                    elif s[j] == ")":
                        bracket_level -= 1
                        if bracket_level == 0:
                            break
                    j += 1
                if j >= n:
                    i += 1
                    continue
                sub_counts = parse_helper(s[i+1:j])
                i = j + 1
                num_str = ""
                while i < n and (s[i].isdigit() or s[i] == "."):
                    num_str += s[i]
                    i += 1
                mult = float(num_str) if num_str else 1.0
                for k, v in sub_counts.items():
                    counts[k] = counts.get(k, 0.0) + v * mult
            else:
                m = re.match(r"^([A-Z][a-z]*)", s[i:])
                if not m:
                    i += 1
                    continue
                el = m.group(1)
                i += len(el)
                num_str = ""
                while i < n and (s[i].isdigit() or s[i] == "."):
                    num_str += s[i]
                    i += 1
                mult = float(num_str) if num_str else 1.0
                counts[el] = counts.get(el, 0.0) + mult
        return counts
    
    try:
        formula_clean = formula.replace(" ", "")
        return parse_helper(formula_clean)
    except Exception as e:
        print(f"Error parsing formula {formula}: {e}")
        return {}

def calculate_properties(composition: dict, default_density: float = None) -> dict:
    total_atoms = sum(composition.values())
    if total_atoms == 0:
        return {f: 0.0 for f in [
            "allelectrons_Total", "density_Total", "allelectrons_Average",
            "val_e_Average", "atomicweight_Average", "ionenergy_Average",
            "el_neg_chi_Average", "R_vdw_element_Average", "R_cov_element_Average",
            "zaratio_Average", "density_Average"
        ]}
    
    total_electrons = 0.0
    weighted_val_e = 0.0
    weighted_weight = 0.0
    weighted_ionenergy = 0.0
    weighted_el_neg = 0.0
    weighted_r_vdw = 0.0
    weighted_r_cov = 0.0
    weighted_zaratio = 0.0
    weighted_density = 0.0
    total_density = 0.0
    
    for sym, count in composition.items():
        el = ELEMENT_DATA.get(sym)
        if not el:
            sym_mapped = NAME_TO_SYMBOL.get(sym.lower())
            el = ELEMENT_DATA.get(sym_mapped) if sym_mapped else None
            
        if el:
            total_electrons += el["Z"] * count
            weighted_val_e += el["val_e"] * count
            weighted_weight += el["atomic_weight"] * count
            weighted_ionenergy += el["ionenergy"] * count
            weighted_el_neg += el["el_neg_chi"] * count
            weighted_r_vdw += el["R_vdw"] * count
            weighted_r_cov += el["R_cov"] * count
            
            za = el["Z"] / el["atomic_weight"] if el["atomic_weight"] > 0 else 0.0
            weighted_zaratio += za * count
            
            weighted_density += el["density"] * count
            total_density += el["density"] * count
        else:
            total_electrons += 8.0 * count
            weighted_val_e += 4.0 * count
            weighted_weight += 16.0 * count
            weighted_ionenergy += 10.0 * count
            weighted_el_neg += 2.0 * count
            weighted_r_vdw += 1.5 * count
            weighted_r_cov += 0.8 * count
            weighted_zaratio += 0.5 * count
            weighted_density += 1.0 * count
            total_density += 1.0 * count
            
    allelectrons_Total = total_electrons
    allelectrons_Average = total_electrons / total_atoms
    val_e_Average = weighted_val_e / total_atoms
    atomicweight_Average = weighted_weight / total_atoms
    ionenergy_Average = weighted_ionenergy / total_atoms
    el_neg_chi_Average = weighted_el_neg / total_atoms
    R_vdw_element_Average = weighted_r_vdw / total_atoms
    R_cov_element_Average = weighted_r_cov / total_atoms
    zaratio_Average = weighted_zaratio / total_atoms
    density_Average = weighted_density / total_atoms
    
    if default_density is not None:
        density_Total = default_density
    else:
        density_Total = density_Average * 3.0
        
    return {
        "allelectrons_Total": round(allelectrons_Total, 4),
        "density_Total": round(density_Total, 4),
        "allelectrons_Average": round(allelectrons_Average, 4),
        "val_e_Average": round(val_e_Average, 4),
        "atomicweight_Average": round(atomicweight_Average, 4),
        "ionenergy_Average": round(ionenergy_Average, 4),
        "el_neg_chi_Average": round(el_neg_chi_Average, 4),
        "R_vdw_element_Average": round(R_vdw_element_Average, 4),
        "R_cov_element_Average": round(R_cov_element_Average, 4),
        "zaratio_Average": round(zaratio_Average, 4),
        "density_Average": round(density_Average, 4),
    }