import math
import random
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

####################################################
#####     V1   Berechnung der Padua-Punkte     #####
####################################################

# --------------------------------------------------
# Funktion zur Berechnung der Padua-Punkte
# --------------------------------------------------

def padua_points(n):
    padua_punkte = []
    
    N = n * (n + 1)
    
    for k in range(N + 1):
        t = k * math.pi / N
        
        x = math.cos(n * t)
        y = math.cos((n + 1) * t)
        
        punkt = (x, y)
        
        # Doppelte Punkte vermeiden (numerische Toleranz!)
        bereits_vorhanden = False
        for p in padua_punkte:
            if abs(p[0] - x) < 1e-10 and abs(p[1] - y) < 1e-10:
                bereits_vorhanden = True
                break
        
        if not bereits_vorhanden:
            padua_punkte.append(punkt)
    
    # Kontrolle der Anzahl der berechneten Padua-Punkte
    erwartete_anzahl = (n + 1) * (n + 2) // 2

    if len(padua_punkte) != erwartete_anzahl:
        print("Falsche Anzahl an Padua-Punkten: " + str(len(padua_punkte)) +
              " statt " + str(erwartete_anzahl))
        return None

    else:
        return padua_punkte


# --------------------------------------------------
# Funktion zur Visualisierung
# --------------------------------------------------

def plot_padua(n):
    
    padua_punkte = padua_points(n)
    
    # Kurve gamma_n(t)
    t_werte = []
    x_kurve = []
    y_kurve = []
    
    feine_aufloesung = 1000
    
    for i in range(feine_aufloesung + 1):
        t = i * math.pi / feine_aufloesung
        t_werte.append(t)
        x_kurve.append(math.cos(n * t))
        y_kurve.append(math.cos((n + 1) * t))
    
    # Plot
    plt.figure()
    
    # Kurve zeichnen
    plt.plot(x_kurve, y_kurve)
    
    # Padua-Punkte zeichnen
    x_padua_punkte = [p[0] for p in padua_punkte]
    y_padua_punkte = [p[1] for p in padua_punkte]
    
    plt.scatter(x_padua_punkte, y_padua_punkte, color = "red", zorder = 2)
    
    plt.title("Padua-Punkte und erzeugende Kurve für n = " + str(n))
    plt.xlabel("x")
    plt.ylabel("y")
    
    plt.gca().set_aspect('equal', adjustable='box')
    plt.grid()
    plt.show()


# --------------------------------------------------
# Beispiel: n = 5 (wie in Fig. 1 im Paper)
# --------------------------------------------------

plot_padua(5)

# for i in range(1, 11):
#     plot_padua(i)





############################################################################
#####     Plot_Testfunktionen_Runge-Funktion_&_Exponentialfunktion     #####
############################################################################

def runge_funktion(x, y):
    return 1 / (1 + 25 * (x*x + y*y))


def exponential_funktion(x, y):
    return math.exp(x + y)


# --------------------------------------------------
# Plot in einem kleineren Bereich
# --------------------------------------------------

# Gitter erzeugen
x = np.linspace(-1, 1, 200)
y = np.linspace(-1, 1, 200)
X, Y = np.meshgrid(x, y)

# Funktionen vektorisieren (damit sie mit Arrays funktionieren)
runge_vec = np.vectorize(runge_funktion)
exp_vec = np.vectorize(exponential_funktion)

Z_runge = runge_vec(X, Y)
Z_exp = exp_vec(X, Y)

# Plot erstellen
fig = plt.figure(figsize=(12, 5))

# Runge-Funktion
ax1 = fig.add_subplot(121, projection='3d')
ax1.plot_surface(X, Y, Z_runge, cmap='viridis')
ax1.set_title("Runge-Funktion")
ax1.set_xlabel("x")
ax1.set_ylabel("y")
ax1.set_zlabel("z")

# Exponential-Funktion
ax2 = fig.add_subplot(122, projection='3d')
ax2.plot_surface(X, Y, Z_exp, cmap='plasma')
ax2.set_title("Exponentialfunktion")
ax2.set_xlabel("x")
ax2.set_ylabel("y")
ax2.set_zlabel("z")

plt.tight_layout()
plt.show()



#####################################################################################################################
#####     V9.1   Plot Testfunktion + Interpolationspolynom inkl. maximaler Fehler für Gitter, Padua, Random     #####
#####################################################################################################################

# --------------------------------------------------
# Gitterpunkte
# --------------------------------------------------

def gitter_punkte(n):

    xs = np.linspace(-1, 1, n + 1)
    ys = np.linspace(-1, 1, n + 1)

    punkte = []

    for i in range(n + 1):
        for j in range(n + 1):
            if i + j <= n:
                punkte.append((xs[i], ys[j]))

    return punkte


# --------------------------------------------------
# Zufallspunkte
# --------------------------------------------------

def zufalls_punkte(n, k):
    random.seed(41 + k)
    anzahl = (n + 1) * (n + 2) // 2
    return [(random.uniform(-1, 1),
             random.uniform(-1, 1)) for _ in range(anzahl)]


# --------------------------------------------------
# Monombasis
# --------------------------------------------------

def monom_basis(n):

    basis = []

    for i in range(n + 1):
        for j in range(n + 1 - i):
            basis.append((i, j))

    return basis


# --------------------------------------------------
# Vandermonde-Matrix
# --------------------------------------------------

def vandermonde_matrix(punkte, n):

    basis = monom_basis(n)
    m = len(basis)

    V = np.zeros((m, m))

    for k, (x, y) in enumerate(punkte):
        for l, (i, j) in enumerate(basis):
            V[k, l] = x**i * y**j

    return V, basis


# --------------------------------------------------
# Konditionszahl der Vandermonde-Matrix
# --------------------------------------------------

def konditionszahl(punkte, n):

    V, basis = vandermonde_matrix(punkte, n)

    kappa = np.linalg.cond(V)

    return kappa


# --------------------------------------------------
# Interpolation
# --------------------------------------------------

def interpolation(punkte, funktion, n):

    V, basis = vandermonde_matrix(punkte, n)
    rechte_seite = np.array([funktion(x, y) for x, y in punkte])

    koeffizienten = np.linalg.solve(V, rechte_seite)

    return koeffizienten, basis


def polynom_wert(x, y, koeffizienten, basis):

    wert = 0

    for c, (i, j) in zip(koeffizienten, basis):
        wert += c * x**i * y**j

    return wert


# --------------------------------------------------
# Maximaler Interpolationsfehler
# --------------------------------------------------

def maximaler_fehler(funktion, koeffizienten, basis):

    xs = np.linspace(-1, 1, 60)
    ys = np.linspace(-1, 1, 60)

    max_fehler = 0

    for x in xs:
        for y in ys:
            fehler = abs(funktion(x, y) -
                         polynom_wert(x, y, koeffizienten, basis))
            if fehler > max_fehler:
                max_fehler = fehler

    return max_fehler


# --------------------------------------------------
# Approximation der Lebesgue-Konstanten
# --------------------------------------------------

def lebesgue_konstante(punkte, n):

    V, basis = vandermonde_matrix(punkte, n)
    V_inv = np.linalg.inv(V)

    xs = np.linspace(-1, 1, 40)
    ys = np.linspace(-1, 1, 40)

    max_wert = 0

    for x in xs:
        for y in ys:

            summe = 0

            for k in range(len(punkte)):

                lagrange_wert = 0

                for j, (i, m) in enumerate(basis):
                    lagrange_wert += V_inv[j, k] * x**i * y**m

                summe += abs(lagrange_wert)

            if summe > max_wert:
                max_wert = summe

    return max_wert


# --------------------------------------------------
# 3D Fehlerfläche (ohne Farbskala)
# --------------------------------------------------

def fehlerflaeche_3d(funktion, punkte, n, titel):

    koeffizienten, basis = interpolation(punkte, funktion, n)

    xs = np.linspace(-1, 1, 80)
    ys = np.linspace(-1, 1, 80)

    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)

    for i in range(len(xs)):
        for j in range(len(ys)):
            Z[j, i] = abs(funktion(X[j, i], Y[j, i]) -
                          polynom_wert(X[j, i], Y[j, i],
                                       koeffizienten, basis))

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, Z)

    ax.set_title(titel)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Fehler")

    plt.show()


# --------------------------------------------------
# Tabelle mit Ergebnissen anzeigen
# --------------------------------------------------

def ergebnisse_als_tabelle(daten, titel):

    fig, ax = plt.subplots()
    ax.axis('off')

    tabelle = ax.table(cellText=daten,
                       colLabels=["n",
                                  "Fehler Gitter",
                                  "Fehler Padua",
                                  "Fehler Zufall",
                                  "Lebesgue G",
                                  "Lebesgue P",
                                  "Lebesgue Z"],
                       loc='center')

    tabelle.auto_set_font_size(False)
    tabelle.set_fontsize(9)
    tabelle.scale(1.2, 1.2)

    plt.title(titel)
    plt.show()


# --------------------------------------------------
# Vergleichsplot inkl. L∞-Visualisierung
# --------------------------------------------------

def vergleichsplot_3d(funktion, punkte, n, titel):

    koeffizienten, basis = interpolation(punkte, funktion, n)

    xs = np.linspace(-1, 1, 100)
    ys = np.linspace(-1, 1, 100)

    X, Y = np.meshgrid(xs, ys)

    Z_funktion = np.zeros_like(X)
    Z_polynom = np.zeros_like(X)

    max_fehler = 0
    x_max = 0
    y_max = 0

    for i in range(len(xs)):
        for j in range(len(ys)):

            f_wert = funktion(X[j, i], Y[j, i])
            p_wert = polynom_wert(X[j, i], Y[j, i],
                                  koeffizienten, basis)

            Z_funktion[j, i] = f_wert
            Z_polynom[j, i] = p_wert

            fehler = abs(f_wert - p_wert)

            if fehler > max_fehler:
                max_fehler = fehler
                x_max = X[j, i]
                y_max = Y[j, i]

    f_max = funktion(x_max, y_max)
    p_max = polynom_wert(x_max, y_max,
                         koeffizienten, basis)

    fehler_text = format(round(max_fehler, 3), "g")

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.plot_surface(X, Y, Z_funktion,
                    color="blue", alpha=0.5)
    ax.plot_surface(X, Y, Z_polynom,
                    color="green", alpha=0.5)

    x_stuetz = [x for (x, y) in punkte]
    y_stuetz = [y for (x, y) in punkte]
    z_stuetz = [funktion(x, y) for (x, y) in punkte]

    ax.scatter(x_stuetz, y_stuetz, z_stuetz,
               color="red", s=40)

    ax.plot([x_max, x_max],
            [y_max, y_max],
            [f_max, p_max],
            color="red", linewidth=3)

    ax.text(x_max, y_max,
            (f_max + p_max) / 2,
            f"||f-p||∞ = {fehler_text}",
            color="red", fontsize=10)

    ax.set_title(titel)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Funktionswert")

    plt.show()
    
    
# --------------------------------------------------
# AUSFÜHRUNG
# --------------------------------------------------

n = 5

G = gitter_punkte(n)
P = padua_points(n)
Z = zufalls_punkte(n, 1)

vergleichsplot_3d(runge_funktion, G, n, "Runge-Funktion (Gitter)")
vergleichsplot_3d(runge_funktion, P, n, "Runge-Funktion (Padua)")
vergleichsplot_3d(runge_funktion, Z, n, "Runge-Funktion (Random)")

vergleichsplot_3d(exponential_funktion, G, n, "Exponentialfunktion (Gitter)")
vergleichsplot_3d(exponential_funktion, P, n, "Exponentialfunktion (Padua)")
vergleichsplot_3d(exponential_funktion, Z, n, "Exponentialfunktion (Random)")
  
    
    


###############################################################################################################
#####     V4_NEU02   Maximaler Fehler bzw. MQF in Abhängigkeit vom Grad n des Interpolationspolynoms      #####
###############################################################################################################

# --------------------------------------------------
# Mittlerer quadratischer Fehler (Approximation der L2-Norm)
# --------------------------------------------------

def mittlerer_quadratischer_fehler(funktion, koeffizienten, basis):

    xs = np.linspace(-1, 1, 60)
    ys = np.linspace(-1, 1, 60)

    summe = 0
    anzahl = 0

    for x in xs:
        for y in ys:
            fehler = funktion(x, y) - polynom_wert(x, y, koeffizienten, basis)
            summe += fehler**2
            anzahl += 1

    return summe / anzahl


# --------------------------------------------------
# 3D Fehlerfläche
# --------------------------------------------------

def error_surface(f, points, n, title):

    coeffs, basis = interpolation(points, f, n)

    xs = np.linspace(-1, 1, 80)
    ys = np.linspace(-1, 1, 80)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)

    for i in range(len(xs)):
        for j in range(len(ys)):
            Z[j, i] = abs(f(X[j, i], Y[j, i]) -
                          polynom_wert(X[j, i], Y[j, i], coeffs, basis))

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, Z, cmap="viridis")
    
    #surf = ax.plot_surface(X, Y, Z, cmap="viridis")
    # fig.colorbar(surf, ax=ax)
    # --> einfügen für zusätzliche Farbskalierung neben der z-Achse 

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Fehler")

    plt.show()


# --------------------------------------------------
# MAXIMALER FEHLER: Vergleich
# --------------------------------------------------

def comparison_test_max_error(f, titel):

    n_values = [2, 3, 4, 5]
    error_grid = []
    error_padua = []
    error_random = []

    for n in n_values:

        pts = gitter_punkte(n)
        coeffs, basis = interpolation(pts, f, n)
        error_grid.append(maximaler_fehler(f, coeffs, basis))

        pts = padua_points(n)
        coeffs, basis = interpolation(pts, f, n)
        error_padua.append(maximaler_fehler(f, coeffs, basis))

        # Mittelwert maximaler Fehler bei den Zufallspunkten:
        anzahl_stichproben = 5
        summe_maximaler_fehler_R = 0
        
        for _ in range(1, anzahl_stichproben + 1):
            pts = zufalls_punkte(n, _)
            coeffs, basis = interpolation(pts, f, n)
            summe_maximaler_fehler_R += maximaler_fehler(f, coeffs, basis)
            
        mittlerer_fehler_R = summe_maximaler_fehler_R / anzahl_stichproben
        error_random.append(mittlerer_fehler_R)

    # normal
    plt.figure()
    plt.plot(n_values, error_grid, label="Gitter")
    plt.plot(n_values, error_padua, label="Padua")
    plt.plot(n_values, error_random, label="Random")
    plt.legend()
    plt.grid()
    plt.title("Maximaler Fehler - " + titel)
    plt.xlabel("Polynomgrad n")
    plt.ylabel("Maximaler Fehler")
    plt.xticks(n_values)
    plt.show()

    
# --------------------------------------------------
# AUSFÜHRUNG
# --------------------------------------------------

comparison_test_max_error(runge_funktion, "Runge-Funktion")
comparison_test_max_error(exponential_funktion, "Exponentialfunktion")

# 3D Fehlerflächen (n=5, Runge)

n = 5
error_surface(runge_funktion, gitter_punkte(n), n,
              "Fehlerfläche - Gitter (Runge-Funktion)")
error_surface(runge_funktion, padua_points(n), n,
              "Fehlerfläche - Padua (Runge-Funktion)")
error_surface(runge_funktion, zufalls_punkte(n, 1), n,
              "Fehlerfläche - Random (Runge-Funktion)")

    
    
# -----------------------------------------------------
# MITTLERER QUADRATISCHER FEHLER: Vergleich
# -----------------------------------------------------

def comparison_test_mqf(f, titel):

    n_values = [2, 3, 4, 5]
    error_grid = []
    error_padua = []
    error_random = []

    for n in n_values:

        pts = gitter_punkte(n)
        coeffs, basis = interpolation(pts, f, n)
        error_grid.append(mittlerer_quadratischer_fehler(f, coeffs, basis))

        pts = padua_points(n)
        coeffs, basis = interpolation(pts, f, n)
        error_padua.append(mittlerer_quadratischer_fehler(f, coeffs, basis))

        # Mittelwert maximaler Fehler bei den Zufallspunkten:
        anzahl_stichproben = 5
        summe_mqf_R = 0
        
        for _ in range(1, anzahl_stichproben + 1):
            pts = zufalls_punkte(n, _)
            coeffs, basis = interpolation(pts, f, n)
            summe_mqf_R += mittlerer_quadratischer_fehler(f, coeffs, basis)
            
        mittlerer_mqf_R = summe_mqf_R / anzahl_stichproben
        error_random.append(mittlerer_mqf_R)

    # normal
    plt.figure()
    plt.plot(n_values, error_grid, label="Gitter")
    plt.plot(n_values, error_padua, label="Padua")
    plt.plot(n_values, error_random, label="Random")
    plt.legend()
    plt.grid()
    plt.title("Mittlerer quadratischer Fehler - " + titel)
    plt.xlabel("Polynomgrad n")
    plt.ylabel("Mittlerer quadratischer Fehler")
    plt.xticks(n_values)
    plt.show()


# --------------------------------------------------
# AUSFÜHRUNG
# --------------------------------------------------

comparison_test_mqf(runge_funktion, "Runge-Funktion")
comparison_test_mqf(exponential_funktion, "Exponentialfunktion")

# 3D Fehlerflächen (n=5, Exponentialfunktion)

n = 5
error_surface(exponential_funktion, gitter_punkte(n), n,
              "Fehlerfläche - Gitter (Exponentialfunktion)")
error_surface(exponential_funktion, padua_points(n), n,
              "Fehlerfläche - Padua (Exponentialfunktion)")
error_surface(exponential_funktion, zufalls_punkte(n, 1), n,
              "Fehlerfläche - Random (Exponentialfunktion)")





####################################################################################################################
#####     V6_NEU03   2 Tabellen mit maximaler Fehler, MQF und Lebesgue Konstante für Gitter, Padua, Random     #####
####################################################################################################################

# --------------------------------------------------
# Tabelle mit Ergebnissen anzeigen
# --------------------------------------------------

def ergebnisse_als_tabelle(daten, titel):

    fig, ax = plt.subplots()
    ax.axis('off')

    tabelle = ax.table(cellText=daten,
                       colLabels=["n",
                                  "Max Fehler G",
                                  "Max Fehler P",
                                  "Max Fehler R",
                                  "MQF G",
                                  "MQF P",
                                  "MQF R",
                                  "Lebesgue G",
                                  "Lebesgue P",
                                  "Lebesgue R",
                                  "Kondition G",
                                  "Kondition P",
                                  "Kondition R"],
                       loc='center')

    tabelle.auto_set_font_size(False)
    tabelle.set_fontsize(9)
    tabelle.scale(1.2, 1.2)

    plt.title(titel)
    plt.show()
    
    
# --------------------------------------------------
# Gesamtauswertung
# --------------------------------------------------

def gesamtauswertung(funktion, name):

    n_werte = [2, 3, 4, 5]
    tabellen_daten = []

    print("\nAuswertung für:", name)
    print("n | Max(G) | Max(P) | Max(R) | MQF(G) | MQF(P) | MQF(R) | Leb(G) | Leb(P) | Leb(R) | Kond(G) | Kond(P) | Kond(R)")
    print("-" * 150)

    for n in n_werte:

        G = gitter_punkte(n)
        P = padua_points(n)

        cG, bG = interpolation(G, funktion, n)
        cP, bP = interpolation(P, funktion, n)

        fehler_G = maximaler_fehler(funktion, cG, bG)
        fehler_P = maximaler_fehler(funktion, cP, bP)

        mqf_G = mittlerer_quadratischer_fehler(funktion, cG, bG)
        mqf_P = mittlerer_quadratischer_fehler(funktion, cP, bP)

        leb_G = lebesgue_konstante(G, n)
        leb_P = lebesgue_konstante(P, n)

        # Konditionszahlen der Vandermonde-Matrizen
        kappa_G = konditionszahl(G, n)
        kappa_P = konditionszahl(P, n)

        # Zufallspunkte (Random-Punkte): Mittelwertbildung über mehrere Stichproben
        anzahl_stichproben = 5
        summe_fehler_R = 0
        summe_mqf_R = 0
        summe_leb_R = 0
        summe_kond_R = 0

        konditionen_random = []

        for _ in range(1, anzahl_stichproben + 1):
            R = zufalls_punkte(n, _)
            cR, bR = interpolation(R, funktion, n)

            summe_fehler_R += maximaler_fehler(funktion, cR, bR)
            summe_mqf_R += mittlerer_quadratischer_fehler(funktion, cR, bR)
            summe_leb_R += lebesgue_konstante(R, n)

            kappa_R = konditionszahl(R, n)
            summe_kond_R += kappa_R
            konditionen_random.append(kappa_R)

        fehler_R = summe_fehler_R / anzahl_stichproben
        mqf_R = summe_mqf_R / anzahl_stichproben
        leb_R = summe_leb_R / anzahl_stichproben
        kappa_R = summe_kond_R / anzahl_stichproben

        print(f"{n} | {fehler_G:.2e} | {fehler_P:.2e} | {fehler_R:.2e} "
              f"| {mqf_G:.2e} | {mqf_P:.2e} | {mqf_R:.2e} "
              f"| {leb_G:.2f} | {leb_P:.2f} | {leb_R:.2f} "
              f"| {kappa_G:.2e} | {kappa_P:.2e} | {kappa_R:.2e}")

        print("  Einzelne Konditionszahlen der Zufallspunktmengen:",
              [float(round(wert, 2)) for wert in konditionen_random])

        tabellen_daten.append([n,
                               f"{fehler_G:.2e}",
                               f"{fehler_P:.2e}",
                               f"{fehler_R:.2e}",
                               f"{mqf_G:.2e}",
                               f"{mqf_P:.2e}",
                               f"{mqf_R:.2e}",
                               f"{leb_G:.2f}",
                               f"{leb_P:.2f}",
                               f"{leb_R:.2f}",
                               f"{kappa_G:.2e}",
                               f"{kappa_P:.2e}",
                               f"{kappa_R:.2e}"])

    ergebnisse_als_tabelle(
        tabellen_daten,
        "Interpolationsfehler, MQF, Lebesgue-Konstanten und Konditionszahlen (" + name + ")"
    )


# --------------------------------------------------
# AUSFÜHRUNG
# --------------------------------------------------

gesamtauswertung(runge_funktion, "Runge-Funktion")
gesamtauswertung(exponential_funktion, "Exponentialfunktion")


