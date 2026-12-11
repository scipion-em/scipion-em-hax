# **************************************************************************
# *
# * Authors:     David Herreros Calero (dherreros@cnb.csic.es) [1]
# *
# * Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC [1]
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 2 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with this program; if not, write to the Free Software
# * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# * 02111-1307  USA
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# *
# **************************************************************************

import os
import numpy as np

from xmipp_metadata.image_handler import ImageHandler

import pyworkflow.protocol.params as params
from pyworkflow.object import Float
from pyworkflow import VERSION_1

from pwem.protocols import ProtAnalysis3D, ProtFlexBase
from pwem.objects import VolumeFlex

import hax
import hax.constants as const


class JaxProtCryoPath(ProtAnalysis3D, ProtFlexBase):
    """ Pseudo-free energy landscape of a HetSIREN or Zernike3Deep latent space, its basins and the minimum
    pseudo-free energy paths between them, with the maps along the path """
    _label = 'pseudo-free energy paths - CryoPath'
    _lastUpdateVersion = VERSION_1

    SPACES = ["features", "latent"]
    PLANNERS = ["fmt", "trrt"]
    BASINS = ["kmeans", "minima", "auto"]
    WEIGHTS = ["barrier", "cost"]

    # --------------------------- DEFINE param functions -----------------------
    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addHidden(params.USE_GPU, params.BooleanParam, default=True,
                       label="Use GPU for execution",
                       help="This protocol has both CPU and GPU implementation.\
                                 Select the one you want to use.")

        form.addHidden(params.GPU_LIST, params.StringParam, default='0',
                       expertLevel=params.LEVEL_ADVANCED,
                       label="Choose GPU IDs",
                       help="Add a list of GPU devices that can be used")

        group = form.addGroup("Data")
        group.addParam('inputParticles', params.PointerParam, label="Input particles",
                       pointerClass='SetOfParticlesFlex', important=True,
                       help="Particles from HetSIREN or Zernike3Deep. Their latents give the landscape and their "
                            "network decodes the maps along the path.")

        group = form.addGroup("Pseudo-free energy")
        group.addParam('k', params.IntParam, default=100, label="Number of neighbours",
                       help="Neighbours of the k-NN pseudo-free energy estimate. Keep it at about 1% of the particles "
                            "or below: larger values smooth the barriers away.")

        group.addParam('space', params.EnumParam, choices=['Features', 'Latent'], default=0,
                       display=params.EnumParam.DISPLAY_HLIST,
                       expertLevel=params.LEVEL_ADVANCED,
                       label="Space",
                       help="Where energies and paths are computed:\n"
                            "\t * Features: decoded Gaussian features (PCA)\n"
                            "\t * Latent: the latent space measured with the decoder's metric (same structural "
                            "distance, no stored features: faster and lighter on large datasets)")

        group = form.addGroup("Basins")
        group.addParam('basins', params.EnumParam, choices=['K-means', 'Energy minima', 'Automatic'], default=0,
                       display=params.EnumParam.DISPLAY_HLIST,
                       label="Basin choice",
                       help="\t * K-means: deepest point of each k-means cluster of the latents\n"
                            "\t * Energy minima: deepest energy minima at least a minimum separation apart\n"
                            "\t * Automatic: as many basins as the landscape holds (see persistence)")

        group.addParam('nBasins', params.IntParam, default=2,
                       condition="basins != 2",
                       label="Number of basins",
                       help="Basins connected by the path. More than two need the FMT path planner.")

        group.addParam('minSeparation', params.FloatParam, allowsNull=True,
                       condition="basins == 1",
                       expertLevel=params.LEVEL_ADVANCED,
                       label="Minimum basin separation",
                       help="Feature-space distance between basins. If not provided, 10% of the feature-space extent.")

        group.addParam('persistence', params.FloatParam, default=1.0,
                       condition="basins == 2",
                       label="Basin persistence (kT)",
                       help="Depth a basin needs below its lowest col to a deeper basin to be kept. Shallower ones "
                            "are merged into it.")

        group.addParam('maxBasinEnergy', params.FloatParam, default=3.0,
                       condition="basins == 2",
                       expertLevel=params.LEVEL_ADVANCED,
                       label="Maximum basin energy (kT)",
                       help="Basins whose bottom is more than this above the deepest one are merged into a neighbour. "
                            "3 kT is 5% of the peak density.")

        group.addParam('selectEnergy', params.FloatParam, allowsNull=True,
                       condition="basins != 1",
                       label="Basin particles within (kT)",
                       help="If provided, the particles of each basin within this energy of its bottom are returned "
                            "as one set per basin.")

        group = form.addGroup("Path")
        group.addParam('pathPlan', params.EnumParam, choices=['FMT', 'T-RRT'], default=0,
                       display=params.EnumParam.DISPLAY_HLIST,
                       expertLevel=params.LEVEL_ADVANCED,
                       label="Path planner",
                       help="\t * FMT: graph search (needed for more than two basins)\n"
                            "\t * T-RRT: sampling")

        group.addParam('nSamples', params.IntParam, default=1000000,
                       condition="pathPlan == 0",
                       expertLevel=params.LEVEL_ADVANCED,
                       label="Graph samples",
                       help="Feature-space samples of the FMT graph. Lower it to save time or memory.")

        group.addParam('weight', params.EnumParam, choices=['Barrier', 'Cost'], default=0,
                       display=params.EnumParam.DISPLAY_HLIST,
                       condition="basins == 2 or nBasins > 2",
                       expertLevel=params.LEVEL_ADVANCED,
                       label="Basin tree weight",
                       help="How basins are joined when there are more than two: by the barrier between them, or by "
                            "the integrated cost of the path.")

        group.addParam('visitOnce', params.BooleanParam, default=False,
                       condition="basins == 2 or nBasins > 2",
                       expertLevel=params.LEVEL_ADVANCED,
                       label="Visit each basin once?",
                       help="Visit each basin once (exact order) instead of walking the basin tree.")

        group.addParam('refine', params.BooleanParam, default=False,
                       label="Refine the path?",
                       help="Refine the path to a minimum pseudo-free energy path and plot the effect "
                            "(path_refinement.png in the extra folder).")

        group = form.addGroup("Outputs")
        group.addParam('pathStates', params.IntParam, default=10,
                       label="Maps along the path",
                       help="Maps decoded at equal steps along the path (ends included), returned as a set of "
                            "volumes. 0 disables it.")

        group.addParam('statesFigure', params.BooleanParam, default=False,
                       label="States figure?",
                       help="Write path_states_figure.png/.pdf to the extra folder: the energy profile over maps "
                            "along the path, coloured by displacement, and their rigid domains. Needs PyVista in "
                            "the hax environment.")

        group.addParam('movie', params.BooleanParam, default=False,
                       label="Path movie?",
                       help="Write path_movie.mp4 to the extra folder with the maps along the path. Needs PyVista "
                            "and ffmpeg in the hax environment.")

    # --------------------------- INSERT steps functions -----------------------
    def _insertAllSteps(self):
        self._insertFunctionStep(self.writeLatentsStep)
        self._insertFunctionStep(self.cryoPathStep)
        self._insertFunctionStep(self.createOutputStep)

    def writeLatentsStep(self):
        latents = np.vstack([particle.getZFlex() for particle in self.inputParticles.get().iterItems()])
        np.save(self._getExtraPath("latents.npy"), latents)

    def cryoPathStep(self):
        basins = self.basins.get()
        args = (f"--reload {self.inputParticles.get().getFlexInfo().modelPath.get()} "
                f"--latents_file {self._getExtraPath('latents.npy')} --output_path {self._getExtraPath()} "
                f"--k {self.k.get()} --space {self.SPACES[self.space.get()]} "
                f"--path_plan {self.PLANNERS[self.pathPlan.get()]} --n_samples {self.nSamples.get()} "
                f"--basins {self.BASINS[basins]} --weight {self.WEIGHTS[self.weight.get()]} "
                f"--path_states {self.pathStates.get()} ")

        if basins == 2:
            args += f"--persistence {self.persistence.get()} --max_basin_energy {self.maxBasinEnergy.get()} "
        else:
            args += f"--n_basins {self.nBasins.get()} "

        if basins == 1 and self.minSeparation.get() is not None:
            args += f"--min_separation {self.minSeparation.get()} "

        if self._selectsBasins():
            args += f"--select_energy {self.selectEnergy.get()} "

        if self.visitOnce:
            args += "--visit_once "

        if self.refine:
            args += "--refine "

        if self.statesFigure:
            args += "--states_figure "

        if self.movie:
            args += "--movie "

        if self.useGpu.get():
            gpu = str(self.getGpuList()[0])
        else:
            gpu = None

        program = hax.Plugin.getProgram("cryopath", gpu)
        self.runJob(program, args, numberOfMpi=1)

    def createOutputStep(self):
        inputSet = self.inputParticles.get()
        sr = inputSet.getSamplingRate()
        progName = inputSet.getFlexInfo().getProgName()

        if self.pathStates.get() > 0:
            states_path = self._getExtraPath("path_states")
            latents = np.load(os.path.join(states_path, "latents.npy"))
            energies = np.load(os.path.join(states_path, "states.npz"))["energy"]

            volSet = self._createSetOfVolumesFlex(progName=progName)
            volSet.getFlexInfo().copyInfo(inputSet.getFlexInfo())
            volSet.setSamplingRate(sr)
            for idx in range(len(latents)):
                fn = os.path.join(states_path, f"state_{idx + 1:02d}.mrc")
                ImageHandler().scaleSplines(fn, fn, finalDimension=inputSet.getXDim(), overwrite=True)
                ImageHandler().setSamplingRate(fn, sr)
                vol = VolumeFlex(progName=progName)
                vol.setLocation(fn)
                vol.setSamplingRate(sr)
                vol.setZFlex(latents[idx])
                vol._cryopathEnergy = Float(energies[idx])
                volSet.append(vol)

            self._defineOutputs(outputVolumes=volSet)
            self._defineSourceRelation(self.inputParticles, volSet)

        if self._selectsBasins():
            data = np.load(self._getExtraPath("basin_particles.npz"))
            basin = np.where((data["basin"] >= 0) & (data["energy_above_bottom"] <= self.selectEnergy.get()),
                             data["basin"], -1)
            names = [str(name) for name in data["basin_names"]]

            partSets = []
            for name in names:
                partSet = self._createSetOfParticlesFlex(suffix=name, progName=progName)
                partSet.copyInfo(inputSet)
                partSet.setHasCTF(inputSet.hasCTF())
                partSets.append(partSet)

            for b, particle in zip(basin, inputSet.iterItems()):
                if b >= 0:
                    partSets[b].append(particle.clone())

            for name, partSet in zip(names, partSets):
                self._defineOutputs(**{f"outputParticles{name}": partSet})
                self._defineSourceRelation(self.inputParticles, partSet)

    # --------------------------- UTILS functions -----------------------------
    def _selectsBasins(self):
        return self.basins.get() != 1 and self.selectEnergy.get() is not None

    # --------------------------- INFO functions -----------------------------
    def _summary(self):
        summary = []
        profile = self._getExtraPath("path_profile.npz")
        if os.path.isfile(profile):
            summary.append(f"Highest pseudo-free energy along the path: {np.load(profile)['energy'].max():.2f} kT "
                           f"(0 = deepest point of the landscape)")
        figures = [fn for fn in ("path_summary.png", "path_refinement.png", "path_states_figure.png", "path_movie.mp4")
                   if os.path.isfile(self._getExtraPath(fn))]
        if figures:
            summary.append("Figures in the extra folder: " + ", ".join(figures))
        return summary

    # ----------------------- VALIDATE functions -----------------------
    def _validate(self):
        """ Try to find errors on define params. """
        errors = []

        inputSet = self.inputParticles.get()
        if inputSet is not None and inputSet.getFlexInfo().getProgName() not in [const.HETSIREN, const.ZERNIKE3D]:
            errors.append("The particles must come from HetSIREN or Zernike3Deep: their network decodes the maps "
                          "along the path.")

        if self.basins.get() != 2 and self.nBasins.get() < 2:
            errors.append("At least two basins are needed.")

        if self.pathPlan.get() == 1 and (self.basins.get() == 2 or self.nBasins.get() > 2):
            errors.append("More than two basins need the FMT path planner.")

        if self.pathStates.get() == 1 or self.pathStates.get() < 0:
            errors.append("Maps along the path must be 0 (disabled) or at least 2.")

        if self._selectsBasins() and self.selectEnergy.get() <= 0:
            errors.append("Basin particles energy must be positive.")

        return errors
