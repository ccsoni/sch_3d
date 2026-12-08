CXX=icpx

OMPFLAG = -fiopenmp
CXXFLAGS=-O3 -std=c++20 $(OMPFLAG)
#CXXFLAGS=-fsanitize=address -g -O1

CPPFLAGS=-D__SOLVER_STRANG__
#CPPFLAGS=-D__SOLVER_SPECTRAL__

# finite-difference points (3/5/7) of the kinetic term; valid only for __SOLVER_STRANG__
CPPFLAGS+=-D__FD_POINTS__=3

CPPFLAGS+=-D__SCH_ISOLATED__
#CPPFLAGS+=-D__SCH_PERIODIC__

CPPFLAGS+=-D__POISSON_ISOLATED__
#CPPFLAGS+=-D__POISSON_PERIODIC__

CPPFLAGS+=-D__SELF_GRAV__


#PRECISION ?= single
PRECISION ?= double

FFTW_ROOT=/work/RTRHD/kohji/depot/intel2025_openmpi/fftw-3.3.10
CPPFLAGS += -I$(FFTW_ROOT)/include

ifeq ($(PRECISION),double)
  CPPFLAGS += -D__WF_DOUBLE__
  FFTW_LIBS = -lfftw3_threads -lfftw3_omp -lfftw3
else ifeq ($(PRECISION),single)
  FFTW_LIBS = -lfftw3f_threads -lfftw3f_omp -lfftw3f
else
  $(error PRECISION must be single or double)
endif

MKLFLAG = -qmkl=sequential
CLIBS=-lm -L$(FFTW_ROOT)/lib $(FFTW_LIBS) $(MKLFLAG)

CXXFLAGS+=-I$(FFTW_ROOT)/include

#IC_OBJ = IC_coherent.o
#IC_OBJ = IC_harmonic.o
IC_OBJ = IC_single_stream.o

SCH_3D_OBJ=main.o io.o evolve.o evolve_strang.o calc_pot.o calc_moment.o init_gk.o $(IC_OBJ)
SCH_3D_DEP:=$(SCH_3D_OBJ)

PSI_TO_MOMENT_OBJ = psi_to_moment.o io.o calc_moment.o
PSI_TO_MOMENT_DEP := $(PSI_TO_MOMENT_OBJ)

sch_3d: $(SCH_3D_DEP)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -o $@ $(SCH_3D_OBJ) $(CLIBS) $(OMPFLAG)

psi_to_moment: $(PSI_TO_MOMENT_DEP)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -o $@ $(PSI_TO_MOMENT_OBJ) $(CLIBS) $(OMPFLAG)

clean:
	rm -rf *.o
	rm -rf *~

distclean: clean
	rm -rf sch_3d
