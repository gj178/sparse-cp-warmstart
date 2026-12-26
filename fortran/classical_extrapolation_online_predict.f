! Classical stress-increment extrapolation baselines for the boundary study.
!
! This module is intentionally independent of the neural residual predictor.
! It uses only the two previously converged stress vectors maintained by the
! host UMAT and performs no tensor rotations, feature construction or GRU work.
! The first two accepted increments use persistence (previous stress).  From
! the third increment onward the candidate is
!
!   sigma*_t = sigma_t + beta * (sigma_t - sigma_{t-1}).
!
! CP_PREDICT_MODE=record logs local Newton iterations without changing sigma0.
! CP_PREDICT_MODE=linear activates the extrapolated stress as sigma0.
! CP_CLASSICAL_BETA sets beta (default 1.0).  Abaqus still performs the full
! CP_Dunne Newton correction, so extrapolation only changes the initial guess.
      module online_predict
      implicit none
      integer, parameter :: ce=1000,ci=8
      integer, save :: omode=0
      logical, save :: silent=.false.
      real(8), save :: beta=1.d0
      character(len=260), save :: logname='W:\results\classical_log.csv'
      logical, save :: tvalid(ce,ci)=.false., tactive(ce,ci)=.false.
      real(8), save :: tdelta(ce,ci,6)
      integer, save :: commits(ce,ci)=0,lastkinc(ce,ci)=-1,iteracc(ce,ci)=0
      integer, save :: curkinc=0,cur_el=1,cur_ip=1
      real(8), save :: cached_dstran(6)=0.d0
      contains
      subroutine online_init()
      integer :: ios
      character(len=32) :: modeenv,envvalue
      call get_environment_variable('CP_PREDICT_MODE',modeenv,status=ios)
      if(ios==0) then
      if(trim(modeenv)=='record') then
      omode=1
      elseif(trim(modeenv)=='linear') then
      omode=2
      else
      omode=0
      end if
      end if
      call get_environment_variable('CP_CLASSICAL_BETA',envvalue,status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) beta
      call get_environment_variable('CP_PREDICT_LOG',logname,status=ios)
      call get_environment_variable('CP_PREDICT_SILENT',envvalue,status=ios)
      if(ios==0) then
      if(trim(envvalue)=='1') silent=.true.
      end if
      if(omode/=0) write(*,*) 'CLASSICAL_PRED initialized mode beta',
     + omode,beta
      end subroutine

      subroutine online_predict_call(noel,npt,dfgrd,spred,usepred)
      use globalvariables,only: statev_sigma_t,statev_sigma_t2
      integer,intent(in)::noel,npt
      real(8),intent(in)::dfgrd(3,3)
      real(8),intent(out)::spred(6)
      logical,intent(out)::usepred
      real(8) :: sg(6),sgprev(6),candidate(6),slope(6)
      integer :: i
      usepred=.false.;spred=0.d0
      if(omode==0 .or. noel>ce .or. npt>ci) return
      cur_el=noel;cur_ip=npt
      if(lastkinc(noel,npt)/=curkinc) then
      lastkinc(noel,npt)=curkinc
      iteracc(noel,npt)=0
      end if
      sg=statev_sigma_t(noel,npt,1:6)
      sgprev=statev_sigma_t2(noel,npt,1:6)
      candidate=sg
      if(commits(noel,npt)>=2) then
      slope=sg-sgprev
      candidate=sg+beta*slope
      else
      slope=0.d0
      end if
      do i=1,6
      tdelta(noel,npt,i)=candidate(i)-sg(i)
      end do
      tvalid(noel,npt)=.true.
      tactive(noel,npt)=(omode==2)
      spred=candidate
      usepred=(omode==2)
      end subroutine

      subroutine set_dstran(v);real(8),intent(in)::v(6)
      cached_dstran=v;end subroutine
      subroutine get_dstran(v);real(8),intent(out)::v(6)
      v=cached_dstran;end subroutine
      subroutine set_call_context(kinc,v)
      integer,intent(in)::kinc;real(8),intent(in)::v(6)
      curkinc=kinc;cached_dstran=v;end subroutine
      subroutine online_add_iter(it)
      integer,intent(in)::it
      if(omode==0)return
      iteracc(cur_el,cur_ip)=iteracc(cur_el,cur_ip)+it
      end subroutine

      subroutine online_commit(kinc,kstep)
      integer,intent(in)::kinc,kstep
      integer::i,j,u,ios
      logical::ex
      if(omode==0)return
      if(silent) then
      do i=1,ce
      do j=1,ci
      if(.not.tvalid(i,j))cycle
      commits(i,j)=commits(i,j)+1
      tvalid(i,j)=.false.
      end do
      end do
      return
      end if
      inquire(file=trim(logname),exist=ex);u=878
      open(u,file=trim(logname),status='unknown',position='append',
     + action='write',iostat=ios)
      if(ios/=0)return
      if(.not.ex) then
      write(u,'(A)',advance='no')
     + 'mode,kinc,kstep,noel,npt,accept,used,stdmax,'
      write(u,'(A)')
     + 'delta1,delta2,delta3,delta4,delta5,delta6,local_iters,gain_pred'
      end if
      do i=1,ce
      do j=1,ci
      if(.not.tvalid(i,j))cycle
      write(u,'(I0,",",I0,",",I0,",",I0,",",I0,",",I0,",",I0,",",ES16.8,6(",",ES16.8),",",I0,",",ES16.8)')
     + omode,kinc,kstep,i,j,merge(1,0,tactive(i,j)),
     + merge(1,0,omode==2.and.tactive(i,j)),0.d0,tdelta(i,j,1:6),
     + iteracc(i,j),beta
      commits(i,j)=commits(i,j)+1
      tvalid(i,j)=.false.
      end do
      end do
      close(u)
      end subroutine
      end module online_predict
