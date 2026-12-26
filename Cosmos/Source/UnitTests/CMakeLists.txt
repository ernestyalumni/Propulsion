ENABLE_TESTING()

ADD_EXECUTABLE(Check
  Algebra/Modules/Vectors/NVector_tests.cpp
  Algebra/Modules/Vectors/Vector3_tests.cpp
  Astrodynamics/TwoBodyAcceleration_tests.cpp
  Astrodynamics/SatelliteModels_tests.cpp
  Astrodynamics/Geopotential_tests.cpp
  Astrodynamics/Estimation_tests.cpp
  Astrodynamics/Frames_tests.cpp
  Astrodynamics/Propagation_tests.cpp
  Astrodynamics/Numerics_tests.cpp
  Astrodynamics/InitialOrbit_tests.cpp
  Astrodynamics/Sgp4_tests.cpp
  Astrodynamics/RelativeMotion_tests.cpp
  Astrodynamics/Ephemeris_tests.cpp
  Astrodynamics/ForceModel_tests.cpp
  Numerical/ExponentiationBySquaring_tests.cpp
  Propulsion/SolidRocketMotor/Components_tests.cpp
  Propulsion/SolidRocketMotor/Systems_tests.cpp
  Numerical/Interpolation/Interpolation_tests.cpp
  Numerical/ODE/ODEIntTestSetup.cpp
  Numerical/ODE/ODEInt_tests.cpp
  Numerical/ODE/Output_tests.cpp
  Numerical/ODE/RKMethods/calculate_hermite_interpolation_tests.cpp
  Numerical/ODE/RKMethods/CalculateError_tests.cpp
  Numerical/ODE/RKMethods/CalculateNewY_tests.cpp
  Numerical/ODE/RKMethods/CalculateNewYAndError_tests.cpp
  Numerical/ODE/RKMethods/Coefficients/ACoefficients_tests.cpp
  Numerical/ODE/RKMethods/Coefficients/KCoefficients_tests.cpp
  Numerical/ODE/RKMethods/ComputePIStepSize_tests.cpp
  Numerical/ODE/RKMethods/HigherOrderIntegrateWithPIControl_tests.cpp
  Numerical/ODE/RKMethods/HigherOrderStepWithPIControl_tests.cpp
  Numerical/ODE/RKMethods/DriverContract_tests.cpp
  Numerical/ODE/RKMethods/IntegrateWithPIControl_tests.cpp
  Numerical/ODE/RKMethods/RungeKuttaMethod_tests.cpp
  Numerical/ODE/RKMethods/StepWithPIControl_tests.cpp
  Numerical/ODE/RKMethods/TestSetup_tests.cpp
  Numerical/ODE/RhsVanDerPol_tests.cpp
  Numerical/ODE/RhsVan_tests.cpp
  Numerical/ODE/StepperBase_tests.cpp
  Numerical/ODE/StepperDopr5_tests.cpp
  Numerical/ODE/StormerMethods/NumerovStep_tests.cpp
  Numerical/ODE/StormerMethods/StormerStep_tests.cpp
  Numerical/Optimization/FindParabolicInterpolation_tests.cpp
  Numerical/Optimization/InitialMinimumBracketing_tests.cpp
  Numerical/Optimization/mins_tests.cpp
  Utilities/BinarySearch_tests.cpp
  )

TARGET_LINK_LIBRARIES(Check
  Numerical
  Utilities
  gtest_main
  )

# Liquid rocket engines, atmospheres and flexible flight. A target of its own, so
# it builds and runs without the rest of the suite.
ADD_EXECUTABLE(CheckVehicle
  Algebra/FixedSize/FixedSize_tests.cpp
  Utilities/Batch_tests.cpp
  Numerical/NumericalFoundations_tests.cpp
  Atmosphere/PlanetaryAtmosphere_tests.cpp
  Atmosphere/Mars_tests.cpp
  Atmosphere/WindAndFlightCondition_tests.cpp
  Aerodynamics/Aerodynamics_tests.cpp
  Propulsion/LiquidRocketEngine/Propellants_tests.cpp
  Propulsion/LiquidRocketEngine/Thermochemistry_tests.cpp
  Propulsion/LiquidRocketEngine/Nozzle_tests.cpp
  Propulsion/LiquidRocketEngine/ThrustChamber_tests.cpp
  Propulsion/LiquidRocketEngine/Cooling_tests.cpp
  Propulsion/LiquidRocketEngine/Turbopump_tests.cpp
  Propulsion/LiquidRocketEngine/Cycle_tests.cpp
  Propulsion/LiquidRocketEngine/EngineDynamics_tests.cpp
  Propulsion/LiquidRocketEngine/CombustionStability_tests.cpp
  Propulsion/LiquidRocketEngine/FeedSystem_tests.cpp
  Dynamics/StructuralModes_tests.cpp
  Dynamics/PropellantSlosh_tests.cpp
  Dynamics/FlexibleBody_tests.cpp
  Dynamics/ThrustVectorControl_tests.cpp
  Flight/AttitudeReference_tests.cpp
  Flight/AscentGuidance_tests.cpp
  Flight/DescentGuidance_tests.cpp
  Flight/Starship_tests.cpp
  Flight/Simulation_tests.cpp
  Flight/Scenarios_tests.cpp
  )

TARGET_LINK_LIBRARIES(CheckVehicle gtest_main)

# Clang on arm64 fuses a * b + c into one rounding by default and Rust never
# does. Without fusion the two languages round alike, which is what the golden
# vectors compare.
TARGET_COMPILE_OPTIONS(CheckVehicle PRIVATE -ffp-contract=off)

INCLUDE(GoogleTest)
gtest_discover_tests(Check)
gtest_discover_tests(CheckVehicle)

SET_TARGET_PROPERTIES(Check CheckVehicle
  PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/")
