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
pressurantStandardDensity = PropsSI("D", "T", 294.261, "P", 101325, headerTankPressurant) * ureg.Unit("kg/m^3") # 70 degF, 14.7 psia
pressurantSpecificGravity = PropsSI("M", headerTankPressurant) / PropsSI("M", "Air") # relative to air, for gas Cv sizing

# CoolProp states, one per control volume. AbstractState updates are much faster than PropsSI string lookups,
# and each update gives every property of that state at once.
# The orifice uses bicubic tables (~300x faster for the P,S lookups it does many of per time step); tabular backends
# don't support the density based inputs the tanks need, so those use the full equation of state.
# The tables are built on the first run (a few seconds) and cached in ~/.CoolProp.
coolPropBackend = "HEOS"
orificeBackend = "BICUBIC&HEOS"
headerTankState = CoolProp.AbstractState(coolPropBackend, headerTankPressurant)
runTankUllageState = CoolProp.AbstractState(coolPropBackend, headerTankPressurant)
orificeState = CoolProp.AbstractState(orificeBackend, headerTankPressurant)

# Real gas isentropic orifice flow from a stagnation state (p0, T0) to a back pressure, SI units in and out.
# The flow chokes at the throat pressure where the isentropic velocity sqrt(2*(h0-h)) reaches the local speed of
# sound (the max of the mass flux rho*sqrt(2*(h0-h))), found here by secant iteration from the ideal gas ratio.
# If the back pressure is above the throat pressure the flow is subsonic and the flux is evaluated at pBack.
def orificeMassFlux(p0, T0, pBack):
    orificeState.update(CoolProp.PT_INPUTS, p0, T0)
    s0 = orificeState.smass()
    h0 = orificeState.hmass()

    def machResidual(p):
        orificeState.update(CoolProp.PSmass_INPUTS, p, s0)
        return 2*(h0 - orificeState.hmass()) - orificeState.speed_sound()**2

    p_a, p_b = 0.52*p0, 0.54*p0
    r_a, r_b = machResidual(p_a), machResidual(p_b)
    for i in range(20):
        if abs(p_b - p_a) < 1e-7*p0 or r_b == r_a:
            break
        p_a, p_b, r_a = p_b, p_b - r_b*(p_b - p_a)/(r_b - r_a), r_b
        r_b = machResidual(p_b)

    # orificeState is at the throat pressure p_b here, move it to the back pressure if the flow is subsonic
    if pBack > p_b:
        orificeState.update(CoolProp.PSmass_INPUTS, pBack, s0)
    return orificeState.rhomass() * math.sqrt(max(2*(h0 - orificeState.hmass()), 0))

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
chamberGasConstant = (8314/18.009) * ureg.Unit("J/kg/K")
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

# Constant rocket properties
T0Te = 1+(chamberGamma-1)/2*nozzleExitMach**(2)
P0Pe = ( T0Te )**( chamberGamma/(chamberGamma-1) )
exitVelocity = ( 2*chamberGamma*chamberGasConstant*chamberTemperature/(chamberGamma-1) * ( 1 - (1/P0Pe)**( (chamberGamma-1) / chamberGamma ) ) ) ** (0.5)
chamberChokedMassFlux = (chamberGamma / (chamberGasConstant*chamberTemperature))**(0.5) * ((chamberGamma+1)/2) ** ( -(chamberGamma+1)/(2*(chamberGamma-1)) )
ambientPressure = 101325 * ureg.pascal

# The simulation loop runs on plain SI floats, pint is too slow to use every time step. Units are put back on for plotting.
bang_lowPressure = bang_lowPressure.to("pascal").magnitude
bang_highPressure = bang_highPressure.to("pascal").magnitude
headerTankVolume = headerTankVolume.to("m^3").magnitude
pressurantStandardDensity = pressurantStandardDensity.to("kg/m^3").magnitude
runTankLiquidDensity = runTankLiquidDensity.to("kg/m^3").magnitude
runTankLiquidCDA = runTankLiquidCDA.to("m^2").magnitude
runTankHeaderInletArea = runTankHeaderInletArea.to("m^2").magnitude
chamberTemperature = chamberTemperature.to("K").magnitude
chamberGasConstant = chamberGasConstant.to("J/kg/K").magnitude
chamberVolume = chamberVolume.to("m^3").magnitude
nozzleThroatArea = nozzleThroatArea.to("m^2").magnitude
nozzleExitArea = nozzleExitArea.to("m^2").magnitude
exitVelocity = exitVelocity.to("m/s").magnitude
chamberChokedMassFlux = chamberChokedMassFlux.to("s/m").magnitude
ambientPressure = ambientPressure.to("pascal").magnitude
dt = dt.to("s").magnitude
timespan = numpy.linspace(0,runTime.to("s").magnitude,numSamples)

# Cv sizing equation unit conversions
psiPerPascal = (1*ureg.pascal).to("psi").magnitude
degRPerKelvin = (1*ureg.kelvin).to("degR").magnitude
cubicFeetPerHourPerCubicMeterPerSecond = (1*ureg.Unit("m^3/s")).to("cubic feet per hour").magnitude

# Tracked Variables in Simulation (SI)
bangValveStatus = numpy.zeros(numSamples)

runTankUllageVolume = numpy.zeros(numSamples)
runTankUllageTemperature = numpy.zeros(numSamples)
runTankUllagePressure = numpy.zeros(numSamples)
runTankUllageMass = numpy.zeros(numSamples)
runTankLiquidMassFlow = numpy.zeros(numSamples)

headerTankPressure = numpy.zeros(numSamples)
headerTankTemperature = numpy.zeros(numSamples)
headerTankMass = numpy.zeros(numSamples)
headerTankUllageMassFlow = numpy.zeros(numSamples)
headerTankUllageCv = numpy.zeros(numSamples)

chamberPressure = numpy.zeros(numSamples)
chamberMass = numpy.zeros(numSamples)
chamberMassFlow = numpy.zeros(numSamples)
chamberThrust = numpy.zeros(numSamples)

# Initial Conditions
bangValveStatus[0] = 0

runTankUllageVolume[0] = (runTankEmptyVolume - runTankLiquidStartingVolume).to("m^3").magnitude
runTankUllageState.update(CoolProp.PT_INPUTS, bang_targetPressure.to("pascal").magnitude, ambientTemperature.to("kelvin").magnitude)
runTankUllageTemperature[0] = runTankUllageState.T()
runTankUllagePressure[0] = runTankUllageState.p()
runTankUllageMass[0] = runTankUllageVolume[0] * runTankUllageState.rhomass()

headerTankState.update(CoolProp.PT_INPUTS, headerTankInitialPressure.to("pascal").magnitude, headerTankInitialTemperature.to("kelvin").magnitude)
headerTankPressure[0] = headerTankState.p()
headerTankTemperature[0] = headerTankState.T()
headerTankMass[0] = headerTankVolume * headerTankState.rhomass()

chamberPressure[0] = (14.7 * ureg.Unit("psi")).to("pascal").magnitude
chamberMass[0] = chamberPressure[0]/chamberGasConstant/chamberTemperature*chamberVolume

actuationFrequency = 500 * ureg.Unit("Hz")
actuationPeriod = 1.0/actuationFrequency
lastActuationTime = -500 # s
for k in range(0,len(timespan)-1):
    curTime = timespan[k]

    if k % 100 == 0:
        print(f"{curTime:.1f} s")

    # Current Properties
    bang = bangValveStatus[k]

    # Calculate mass flow rate from header tank to run tank (negative when the run tank backflows into the header tank)
    headerTankUllageMassFlow[k] = 0
    if bang:
        flowReversed = 1
        upstreamPressure = headerTankPressure[k]
        upstreamTemperature = headerTankTemperature[k]
        downstreamPressure = runTankUllagePressure[k]
        if runTankUllagePressure[k] > headerTankPressure[k]:
            flowReversed = -1
            upstreamPressure = runTankUllagePressure[k]
            upstreamTemperature = runTankUllageTemperature[k]
            downstreamPressure = headerTankPressure[k]

        headerTankUllageMassFlow[k] = flowReversed * runTankHeaderInletArea * orificeMassFlux(upstreamPressure, upstreamTemperature, downstreamPressure)

        # Cv needed to pass this flow. Gas sizing equations, Q in SCFH, P in psia, T1 in degR, G relative to air:
        #   critical (P2 < P1/2): Q = 816 Cv P1 / sqrt(G T1)
        #   subcritical:          Q = 963 Cv sqrt(dP (P1 + P2)) / sqrt(G T1)
        Q_standard = abs(headerTankUllageMassFlow[k]) / pressurantStandardDensity * cubicFeetPerHourPerCubicMeterPerSecond
        P1 = upstreamPressure * psiPerPascal
        P2 = downstreamPressure * psiPerPascal
        T1 = upstreamTemperature * degRPerKelvin
        if P2 < P1/2:
            headerTankUllageCv[k] = Q_standard * (pressurantSpecificGravity*T1)**0.5 / (816*P1)
        elif P1 > P2:
            headerTankUllageCv[k] = Q_standard * (pressurantSpecificGravity*T1)**0.5 / (963*((P1 - P2)*(P1 + P2))**0.5)

    # Calculate mass flow rate of exhaust out of rocket engine for this time step
    chamberPressure[k] = chamberMass[k]/chamberVolume*chamberGasConstant*chamberTemperature
    chamberMassFlow[k] = chamberPressure[k]*nozzleThroatArea*chamberChokedMassFlux

    # Calculate rocket properties at current timestep
    chamberThrust[k] = chamberMassFlow[k] * exitVelocity + (chamberPressure[k]/P0Pe - ambientPressure)*nozzleExitArea

    # Calculate mass flow rate of liquid out of run tank for this time step
    liquidDiffPressure = runTankUllagePressure[k] - chamberPressure[k]
    runTankLiquidMassFlow[k] = 0
    if liquidDiffPressure > 0: # if negative pressure just assume nothing happens
        runTankLiquidMassFlow[k] = runTankLiquidCDA * (2*liquidDiffPressure*runTankLiquidDensity)**(0.5)

    # Update the next time step properties
    #  - remove mass from header tank (-ullageMassFlow*dt)
    #  - add mass to ullage of run tank (+ullageMassFlow*dt)
    #  - increase volume of ullage by amount of volume of liquid removed (liquidMassFlow/rho*dt)
    #  - update each control volume's coolprop state with its new density:
    #      a control volume losing gas (or closed) expands/compresses isentropically,
    #      a control volume gaining gas takes on the upstream flow enthalpy, less the P dV work the ullage does on the liquid
    HT_dm = -headerTankUllageMassFlow[k]*dt
    RTU_dm = headerTankUllageMassFlow[k]*dt
    RKT_dm = (runTankLiquidMassFlow[k] - chamberMassFlow[k])*dt

    headerTankMass[k+1] = headerTankMass[k] + HT_dm
    runTankUllageMass[k+1] = runTankUllageMass[k] + RTU_dm
    runTankUllageVolume[k+1] = runTankUllageVolume[k] + runTankLiquidMassFlow[k]/runTankLiquidDensity*dt
    chamberMass[k+1] = chamberMass[k] + RKT_dm

    # Properties at this time step, read before either state is moved to the next time step
    HT_Enthalpy_k = headerTankState.hmass()
    HT_InternalEnergy_k = headerTankState.umass()
    HT_Entropy_k = headerTankState.smass()
    RTU_Enthalpy_k = runTankUllageState.hmass()
    RTU_InternalEnergy_k = runTankUllageState.umass()
    RTU_Entropy_k = runTankUllageState.smass()

    if headerTankUllageMassFlow[k] > 0:
        # Ullage gaining gas from header tank: m2 u2 = m1 u1 + h_in dm - P dV
        RTU_dV = runTankUllageVolume[k+1] - runTankUllageVolume[k]
        u_f = (HT_Enthalpy_k*RTU_dm + RTU_InternalEnergy_k*runTankUllageMass[k] - runTankUllagePressure[k]*RTU_dV)/runTankUllageMass[k+1]
        runTankUllageState.update(CoolProp.DmassUmass_INPUTS, runTankUllageMass[k+1]/runTankUllageVolume[k+1], u_f)
    else:
        # Ullage closed or losing gas, constant entropy expansion/compression
        runTankUllageState.update(CoolProp.DmassSmass_INPUTS, runTankUllageMass[k+1]/runTankUllageVolume[k+1], RTU_Entropy_k)
    runTankUllageTemperature[k+1] = runTankUllageState.T()
    runTankUllagePressure[k+1] = runTankUllageState.p()

    if headerTankUllageMassFlow[k] < 0:
        # Header tank gaining gas backflowing from ullage, fixed volume: m2 u2 = m1 u1 + h_in dm
        u_f = (RTU_Enthalpy_k*HT_dm + HT_InternalEnergy_k*headerTankMass[k])/headerTankMass[k+1]
        headerTankState.update(CoolProp.DmassUmass_INPUTS, headerTankMass[k+1]/headerTankVolume, u_f)
    else:
        # Header tank closed or losing gas, constant entropy expansion
        headerTankState.update(CoolProp.DmassSmass_INPUTS, headerTankMass[k+1]/headerTankVolume, HT_Entropy_k)
    headerTankTemperature[k+1] = headerTankState.T()
    headerTankPressure[k+1] = headerTankState.p()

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

# Put units back on for plotting
timespan = timespan * ureg.second
runTankUllageVolume = runTankUllageVolume * ureg.Unit("m^3")
runTankUllageTemperature = runTankUllageTemperature * ureg.kelvin
runTankUllagePressure = runTankUllagePressure * ureg.pascal
runTankUllageMass = runTankUllageMass * ureg.Unit("kg")
runTankLiquidMassFlow = runTankLiquidMassFlow * ureg.Unit("kg/s")
headerTankVolume = headerTankVolume * ureg.Unit("m^3")
headerTankPressure = headerTankPressure * ureg.pascal
headerTankTemperature = headerTankTemperature * ureg.kelvin
headerTankMass = headerTankMass * ureg.Unit("kg")
headerTankUllageMassFlow = headerTankUllageMassFlow * ureg.Unit("kg/s")
headerTankUllageCv = headerTankUllageCv * ureg.Unit("")
chamberPressure = chamberPressure * ureg.pascal
chamberMass = chamberMass * ureg.Unit("kg")
chamberMassFlow = chamberMassFlow * ureg.Unit("kg/s")
chamberThrust = chamberThrust * ureg.Unit("N")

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
