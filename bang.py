# Fluid properties
import CoolProp
from CoolProp.CoolProp import PhaseSI, PropsSI, get_global_param_string
import CoolProp.CoolProp as CoolPropModule

# Unit management
import pint
ureg = pint.UnitRegistry()
ureg.setup_matplotlib(True)

# Math
import numpy
import math

# Plotting
import matplotlib.pyplot as plt

import time

print("bang sim")

ambientTemperature = 300 * ureg.Unit("kelvin")

# Bang-Bang Controller Properties
bang_targetPressure = 550 * ureg.Unit("psi")
bang_range = 25 * ureg.Unit("psi")
bang_lowPressure = bang_targetPressure - bang_range
bang_highPressure = bang_targetPressure + bang_range

# Header Tank Properties
headerTankPressurant = "Nitrogen"
headerTankVolume = 18 * ureg.Unit("liter")
headerTankInitialPressure = 4500 * ureg.Unit("psi")
headerTankInitialTemperature = ambientTemperature
headerTankGamma = 1.4
headerTankGasConstant = 297 * ureg.Unit("J/kg/K")
headerTankPressurantChokedPressRatio = (2/(headerTankGamma+1))**( headerTankGamma/(headerTankGamma-1) )
headerTankEntropy = PropsSI("Smass", "P", headerTankInitialPressure.to("pascal").magnitude, "T", headerTankInitialTemperature.to("kelvin").magnitude, headerTankPressurant) * ureg.Unit("J/kg/K")

# Run Tank Properties
runTankEmptyVolume = 70 * ureg.Unit("liter")
runTankHeaderInletDiameter = .1 * ureg.Unit("in")
runTankLiquidStartingVolume = 0.95 *runTankEmptyVolume
runTankLiquidDensity = 1000 * ureg.Unit("kg/m^3")
runTankLiquidCDA = 0.11 * ureg.Unit("in^2")
runTankHeaderInletArea = math.pi/4 * runTankHeaderInletDiameter**2

# Combustion Properties
chamberTemperature = 2443 * ureg.Unit("K")
chamberGamma = 1.2330
chamberGasConstant = (8134/18.009) * ureg.Unit("J/kg/K")
chamberInitialPressure = 500 * ureg.Unit("psi")
chamberVolume = 140 * ureg.Unit("in^3")

# Nozzle Parameters
nozzleThroatDiameter = 1.99 * ureg.Unit("in")
nozzleExitDiameter = 5.06 * ureg.Unit("in")
nozzleThroatArea = math.pi/4 * nozzleThroatDiameter**2
nozzleExitArea = math.pi/4 * nozzleExitDiameter**2
nozzleExitMach = 3.05

# Simulation Properties
runTime = 15 * ureg.second 
dt = 0.001 * ureg.second
numSamples = math.ceil(runTime/dt)
timespan = numpy.linspace(0,runTime,numSamples)

# Tracked Variables in Simulation
bangValveStatus = numpy.zeros(numSamples, pint.Quantity)

runTankUllageVolume = numpy.zeros(numSamples, pint.Quantity) * ureg.liter
runTankUllageTemperature = numpy.zeros(numSamples, pint.Quantity) * ureg.kelvin
runTankUllagePressure = numpy.zeros(numSamples, pint.Quantity) * ureg.pascal
runTankUllageMass = numpy.zeros(numSamples, pint.Quantity) * ureg.Unit("kg")
runTankLiquidMassFlow = numpy.zeros(numSamples, pint.Quantity) * ureg.Unit("kg/s")

headerTankPressure = numpy.zeros(numSamples, pint.Quantity) * ureg.pascal
headerTankTemperature = numpy.zeros(numSamples, pint.Quantity) * ureg.Unit("kelvin")
headerTankMass = numpy.zeros(numSamples, pint.Quantity) * ureg.Unit("kg")
headerTankUllageMassFlow = numpy.zeros(numSamples, pint.Quantity) * ureg.Unit("kg/s")
headerTankUllageCv = numpy.zeros(numSamples, pint.Quantity) * ureg.Unit("")

chamberPressure = numpy.zeros(numSamples, pint.Quantity) * ureg.pascal
chamberMass = numpy.zeros(numSamples, pint.Quantity) * ureg.Unit("kg")
chamberMassFlow = numpy.zeros(numSamples, pint.Quantity) * ureg.Unit("kg/s")
chamberThrust = numpy.zeros(numSamples, pint.Quantity) * ureg.Unit("N")

# Initial Conditions
bangValveStatus[0] = 0

runTankUllageVolume[0] = runTankEmptyVolume - runTankLiquidStartingVolume
runTankUllageTemperature[0] = ambientTemperature
runTankUllagePressure[0] = bang_targetPressure
runTankUllageMass[0] = runTankUllageVolume[0] * PropsSI("D", "T", runTankUllageTemperature[0].to("kelvin").magnitude, "P", runTankUllagePressure[0].to("pascal").magnitude, headerTankPressurant) * ureg.Unit("kg/m**3")

headerTankPressure[0] = headerTankInitialPressure
headerTankTemperature[0] = ambientTemperature
headerTankMass[0] = headerTankVolume * PropsSI("D", "T", headerTankTemperature[0].to("kelvin").magnitude, "P", headerTankPressure[0].to("pascal").magnitude, headerTankPressurant) * ureg.Unit("kg/m**3")

chamberPressure[0] = 14.7 * ureg.Unit("psi")
chamberMass[0] = (chamberPressure[0].to("pascal")/chamberGasConstant/chamberTemperature*chamberVolume.to("m^3")).to("kg")

actuationFrequency = 500 * ureg.Unit("Hz")
actuationPeriod = 1.0/actuationFrequency
lastActuationTime = -500 * ureg.Unit("s")
for k in range(0,len(timespan)-1):
    curTime = timespan[k]
    
    if k % 100 == 0:
        print(curTime)

    # Current Properties
    bang = bangValveStatus[k]

    # Calculate mass flow rate from header tank to run tank
    headerTankUllageMassFlow[k] = 0 * ureg.Unit("kg/s")
    if bang:
        pressRatio = runTankUllagePressure[k]/headerTankPressure[k]
        flowReversed = 1
        if (pressRatio > 1):
            flowReversed = -1
            pressRatio = 1/pressRatio

        # https://www.fnw.com/FNWValve/assets/images/PDFs/FNW/tech_AboutCv.pdf
        if pressRatio < headerTankPressurantChokedPressRatio:
            # sonic
            headerTankUllageMassFlow[k] = runTankHeaderInletArea * headerTankPressure[k] * (headerTankGamma / headerTankGasConstant / headerTankTemperature[k])**(0.5) * ( (headerTankGamma+1)/2 ) ** ( -(headerTankGamma+1) / (2*(headerTankGamma-1)) )
            headerTankUllageMassFlow[k] = flowReversed*headerTankUllageMassFlow[k].to("kg/s")
        else:
            # subsonic
            Mach = ((pressRatio**( -(headerTankGamma-1)/headerTankGamma ) - 1)*2/(headerTankGamma-1))**(0.5)
            mdot = flowReversed*runTankHeaderInletArea.to("m**2") * headerTankPressure[k].to("pascal") * (headerTankGamma / headerTankGasConstant.to("J/kg/K") / headerTankTemperature[k].to("kelvin"))**0.5 * Mach * (1 + ((headerTankGamma-1)/2)*Mach**2)**( -(headerTankGamma+1)/(2*headerTankGamma-2) )
            headerTankUllageMassFlow[k] = mdot.to("kg/s")

        # calculate cv, need flow properties through pipe from header tank to prop tank
        rho = ( 1 + (headerTankGamma-1)/2 )**( -1/(headerTankGamma-1) ) * headerTankMass[k]/headerTankVolume
        P = ( 1 + (headerTankGamma-1)/2 )**( -headerTankGamma/(headerTankGamma-1) ) * headerTankPressure[k]
        T = ( 1 + (headerTankGamma-1)/2 )**( -1 ) * headerTankTemperature[k]
        Q = headerTankUllageMassFlow[k]/rho
        G = rho.to("kg/m^3")/(1000*ureg.Unit("kg/m^3"))
        Zref = PropsSI("Z", "T", 294.261, "P", 101325, headerTankPressurant)
        Z = PropsSI("Z", "T", T.to("K").magnitude, "P", P.to("pascal").magnitude, headerTankPressurant)
        Q_standard = Q.to("cubic feet per hour") * P.to("psi")/14.7 * 529.67*ureg.Unit("degR")/T.to("degR") * Z/Zref
        #print(rho.to("kg/m^3"))
        #print(T)
        #print(Q_standard)
        #print(G.magnitude)
        #print(headerTankPressure[k].to("psi"))
        headerTankUllageCv[k] = Q_standard.magnitude * ( G.magnitude*T.to("degR").magnitude )**0.5 / 816 / headerTankPressure[k].to("psi").magnitude

    # Calculate mass flow rate of exhaust out of rocket engine for this time step
    chamberPressure[k] = (chamberMass[k]/chamberVolume).to("kg/m^3")*chamberGasConstant*chamberTemperature
    chamberMassFlow[k] = chamberPressure[k]*nozzleThroatArea * (chamberGamma / (chamberGasConstant*chamberTemperature))**(0.5) * ((chamberGamma+1)/2) ** ( -(chamberGamma+1)/(2*(chamberGamma-1)) )

    # Calculate rocket properties at current timestep
    T0Te = 1+(chamberGamma-1)/2*nozzleExitMach**(2)
    P0Pe = ( T0Te )**( chamberGamma/(chamberGamma-1) )
    exitVelocity = ( 2*chamberGamma*chamberGasConstant*chamberTemperature/(chamberGamma-1) * ( 1 - (1/P0Pe)**( (chamberGamma-1) / chamberGamma ) ) ) ** (0.5)
    chamberThrust[k] = chamberMassFlow[k] * exitVelocity + (chamberPressure[k]/P0Pe - (10325 * ureg.pascal))*nozzleExitArea
    
    # Calculate mass flow rate of liquid out of run tank for this time step
    liquidDiffPressure = runTankUllagePressure[k] - chamberPressure[k]
    runTankLiquidMassFlow[k] = 0 * ureg.Unit("kg/s")
    if liquidDiffPressure > 0: # if negative pressure just assume nothing happens
        runTankLiquidMassFlow[k] = (runTankLiquidCDA * (2*liquidDiffPressure*runTankLiquidDensity)**(0.5)).to("kg/s")

    # Update the next time step properties
    #  - remove mass from header tank (-ullageMassFlow*dt)
    #  - add mass to ullage of run tank (+ullageMassFlow*dt)
    #  - increase volume of ullage by amount of volume of liquid removed (liquidMassFlow/rho*dt)
    #  - lookup pressure and temperature from coolprop using constant Enthalpy process with new density of each control volume
    HT_dm = -headerTankUllageMassFlow[k]*dt
    RTU_dm = headerTankUllageMassFlow[k]*dt
    RKT_dm = (runTankLiquidMassFlow[k] - chamberMassFlow[k])*dt

    headerTankMass[k+1] = headerTankMass[k] + HT_dm
    runTankUllageMass[k+1] = runTankUllageMass[k] + RTU_dm
    runTankUllageVolume[k+1] = runTankUllageVolume[k] + runTankLiquidMassFlow[k]/runTankLiquidDensity*dt
    chamberMass[k+1] = chamberMass[k] + RKT_dm

    if bang:
        # Bang valve is open, flow work from header tank supply is added to internal energy of gas in ullage
        RTU_InternalEnergy_k = PropsSI("Umass", "P", runTankUllagePressure[k].to("pascal").magnitude, "D", (runTankUllageMass[k]/runTankUllageVolume[k]).to("kg/m**3").magnitude, headerTankPressurant) * ureg.Unit("J/kg")
        HT_FlowEnthalpy_k = PropsSI("Hmass", "P", headerTankPressure[k].to("pascal").magnitude, "T", headerTankTemperature[k].to("kelvin").magnitude, headerTankPressurant) * ureg.Unit("J/kg")
        u_f = (HT_FlowEnthalpy_k*abs(HT_dm) + RTU_InternalEnergy_k*runTankUllageMass[k])/runTankUllageMass[k+1]
        runTankUllageTemperature[k+1] = PropsSI("T", "Umass", u_f.to("J/kg").magnitude, "D", (runTankUllageMass[k+1]/runTankUllageVolume[k+1]).to("kg/m**3").magnitude, headerTankPressurant) * ureg.Unit("kelvin")
        runTankUllagePressure[k+1] = PropsSI("P", "Umass", u_f.to("J/kg").magnitude, "D", (runTankUllageMass[k+1]/runTankUllageVolume[k+1]).to("kg/m**3").magnitude, headerTankPressurant) * ureg.Unit("pascal")
    else:
        # Bang valve is closed, constant entropy expansion/compression
        RTU_Entropy_k = PropsSI("Smass", "P", runTankUllagePressure[k].to("pascal").magnitude, "T", runTankUllageTemperature[k].to("kelvin").magnitude, headerTankPressurant) * ureg.Unit("J/kg/K")
        runTankUllageTemperature[k+1] = PropsSI("T", "Smass", RTU_Entropy_k.to("J/kg/K").magnitude, "D", (runTankUllageMass[k+1]/runTankUllageVolume[k+1]).to("kg/m**3").magnitude, headerTankPressurant) * ureg.Unit("kelvin")
        runTankUllagePressure[k+1] = PropsSI("P", "Smass", RTU_Entropy_k.to("J/kg/K").magnitude, "D", (runTankUllageMass[k+1]/runTankUllageVolume[k+1]).to("kg/m**3").magnitude, headerTankPressurant) * ureg.Unit("pascal")

    # constant entropy process
    headerTankTemperature[k+1] = PropsSI("T", "Smass", headerTankEntropy.to("J/kg/K").magnitude, "D", (headerTankMass[k+1]/headerTankVolume).to("kg/m**3").magnitude, headerTankPressurant) * ureg.Unit("kelvin")
    headerTankPressure[k+1] = PropsSI("P", "Smass", headerTankEntropy.to("J/kg/K").magnitude, "D", (headerTankMass[k+1]/headerTankVolume).to("kg/m**3").magnitude, headerTankPressurant) * ureg.Unit("pascal")

    # Control logic for next time step
    if runTankUllagePressure[k] < bang_lowPressure:
        bangValveStatus[k+1] = 1
        lastActuationTime = curTime
    elif runTankUllagePressure[k] > bang_highPressure:
        bangValveStatus[k+1] = 0
        lastActuationTime = curTime
    else:
        bangValveStatus[k+1] = bang

print("Simulation Complete") 

# Ullage Parameters
fig, ((ax1,ax2,ax3),(ax4,ax5,ax6),(ax7,ax8,ax9),(ax10,ax11,ax12)) = plt.subplots(4,3)

ax1.xaxis.set_units(ureg.seconds)
ax1.yaxis.set_units(ureg.Unit("kg/s"))
ax1.grid(True)
ax1.plot(timespan, headerTankUllageMassFlow, label="Header Tank Mass Flow")
ax1.title.set_text("Header Tank Mass Flow")

ax2.xaxis.set_units(ureg.seconds)
ax2.yaxis.set_units(ureg.psi)
ax2.grid(True)
ax2.plot(timespan, headerTankPressure, label="Header Tank Pressure")
ax2.title.set_text("Header Tank Pressure")

ax3.xaxis.set_units(ureg.seconds)
ax3.yaxis.set_units(ureg.kelvin)
ax3.grid(True)
ax3.plot(timespan, headerTankTemperature, label="Header Tank Temperature")
ax3.title.set_text("Header Tank Temperature")

ax4.xaxis.set_units(ureg.seconds)
ax4.yaxis.set_units(ureg.Unit("kg/s"))
ax4.grid(True)
ax4.plot(timespan, runTankLiquidMassFlow, label="Run Tank Liquid Mass Flow")
ax4.title.set_text("Run Tank Liquid Mass Flow")

ax5.xaxis.set_units(ureg.seconds)
ax5.yaxis.set_units(ureg.psi)
ax5.grid(True)
ax5.plot(timespan, runTankUllagePressure, label="Run Tank Ullage Pressure")
ax5.title.set_text("Run Tank Ullage Pressure")

ax6.xaxis.set_units(ureg.seconds)
ax6.yaxis.set_units(ureg.kelvin)
ax6.grid(True)
ax6.plot(timespan, runTankUllageTemperature, label="Run Tank Ullage Temperature")
ax6.title.set_text("Run Tank Ullage Temperature")

ax7.xaxis.set_units(ureg.seconds)
ax7.yaxis.set_units(ureg.Unit("psi"))
ax7.grid(True)
ax7.plot(timespan, chamberPressure, label="Chamber Pressure")
ax7.title.set_text("Chamber Pressure")

ax8.xaxis.set_units(ureg.seconds)
ax8.yaxis.set_units(ureg.Unit("lbf"))
ax8.grid(True)
ax8.plot(timespan, chamberThrust, label="Chamber Thrust")
ax8.title.set_text("Chamber Thrust")

ax9.xaxis.set_units(ureg.seconds)
ax9.yaxis.set_units(ureg.Unit(""))
ax9.grid(True)
ax9.plot(timespan, headerTankUllageCv, label="Pressurant Cv")
ax9.title.set_text("Pressurant Cv")

ax10.xaxis.set_units(ureg.seconds)
ax10.yaxis.set_units(ureg.Unit("kg/m^3"))
ax10.grid(True)
ax10.plot(timespan, headerTankMass/headerTankVolume, label="Header Tank Ullage Density")
ax10.title.set_text("Header Tank Ullage Density")

ax11.xaxis.set_units(ureg.seconds)
ax11.yaxis.set_units(ureg.Unit("kg/m^3"))
ax11.grid(True)
ax11.plot(timespan, runTankUllageMass/runTankUllageVolume, label="Run Tank Ullage Density")
ax11.title.set_text("Run Tank Ullage Density")

plt.tight_layout()
plt.show()