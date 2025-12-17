import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
#charger le dataset
path= kagglehub.dataset_download("spscientist/students-performance-in-exams")
data = pd.read_csv(path + "/StudentsPerformance.csv")
data.head()
#ajout col avr
data['average_score']=(data['math score']+data['reading score']+data['writing score'])/3

#parametre loi normale
moyenne = data['average_score'].mean()
ecarttype= data['average_score'].std()

#fct densite
def densite(x, moyenne, ecarttype):
    coeff = 1 / (ecarttype * np.sqrt(2 * np.pi))
    exponent = -0.5 * ((x - moyenne) / ecarttype) ** 2
    return coeff * np.exp(exponent)

x=np.linspace(0, 100, 200)
y=densite(x, moyenne, ecarttype)    

#tracer la courbe
plt.plot(x, y, label='Densite de probabilite', color='blue')
#histogramme
plt.title('Distribution des scores moyens des etudiants')
plt.hist(data['average_score'], bins=20, density=True, alpha=0.5,edgecolor='black', color='gray', label='Histogramme des scores moyens')
plt.xlabel('Score moyen')
plt.ylabel('Densite de probabilite')
plt.axvline(moyenne, color='red', linestyle='--', label='Moyenne')
plt.legend()
plt.show()






